"""Core training engine: preprocessing, honest splits, baselines, model selection, bundles.

The default backend is scikit-learn. TensorFlow/Keras is only imported when
backend="keras" is requested.
"""

from __future__ import annotations

import contextlib
import json
import platform
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from datapredictor import __version__
from datapredictor.data import FeatureSpec, normalize_dataframe, parse_feature_cols, read_csv_file
from datapredictor.quality import column_kind, is_constant, is_id_like, profile_dataset

SKLEARN_MODELS = ("ridge", "random_forest", "gradient_boosting")
MODEL_CHOICES = ("auto", *SKLEARN_MODELS, "keras")
BACKENDS = ("sklearn", "keras")
# Tie-break order: simpler models win ties.
SIMPLICITY_ORDER = {"ridge": 0, "random_forest": 1, "gradient_boosting": 2, "keras": 3}
MIN_ROWS = 5
MIN_IMPORTANCE_ROWS = 3


@dataclass
class ModelBundle:
    """A trained model plus everything needed to score new data."""

    model: Any
    metadata: dict[str, Any]
    backend: str = "sklearn"
    preprocessor: Any | None = None
    model_path: Path | None = None
    legacy: bool = False


@dataclass
class TrainResult:
    """Outcome of train_pipeline: the bundle, metrics, warnings, and report data."""

    bundle: ModelBundle
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def model_path(self) -> Path | None:
        return self.bundle.model_path


# --------------------------------------------------------------------------- metrics


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float | None]:
    """Return MAE, RMSE, and R^2. R^2 is None with fewer than 2 samples or zero target variance."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(yt) == 0:
        return {"mae": None, "rmse": None, "r2": None}
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    r2: float | None = None
    if len(yt) >= 2:
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        if ss_tot > 0:
            r2 = float(1.0 - np.sum(err**2) / ss_tot)
    return {"mae": mae, "rmse": rmse, "r2": r2}


# --------------------------------------------------------------------------- preprocessing


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric, categorical, unsupported) column names."""
    numeric: list[str] = []
    categorical: list[str] = []
    unsupported: list[str] = []
    for col in X.columns:
        kind = column_kind(X[col])
        if kind == "numeric":
            numeric.append(col)
        elif kind == "categorical":
            categorical.append(col)
        else:
            unsupported.append(col)
    return numeric, categorical, unsupported


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer: median-impute + scale numeric, constant-impute + one-hot categorical.

    Empty numeric or categorical subsets are handled gracefully. Columns are selected by name,
    so column order at prediction time does not matter.
    """
    numeric, categorical, unsupported = split_feature_types(X)
    if unsupported:
        raise ValueError(
            f"Unsupported feature column type(s) for {unsupported}: only numeric, text/categorical, "
            "and boolean columns are supported."
        )
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        cat_cols = categorical
        X_cat = X[cat_cols].astype(object).where(X[cat_cols].notna(), np.nan)
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
        del X_cat
    if not transformers:
        raise ValueError("No usable feature columns to preprocess.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _prepare_features(X: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Cast categorical columns to strings (keeping NaN) so mixed types encode consistently."""
    X = X.copy()
    for col in categorical:
        s = X[col]
        X[col] = s.astype(object).where(s.notna(), np.nan).map(lambda v: v if pd.isna(v) else str(v))
    return X


# --------------------------------------------------------------------------- features / target


def _resolve_target(df: pd.DataFrame, target_col: str | None) -> tuple[str, pd.Series]:
    if target_col is None:
        target_col = str(df.columns[-1])
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. Available columns: {list(df.columns)}"
        )
    raw = df[target_col]
    y = pd.to_numeric(raw, errors="coerce")
    bad = y.isna() & raw.notna()
    if bad.any():
        examples = raw[bad].astype(str).unique()[:3].tolist()
        raise ValueError(
            f"Target column '{target_col}' contains non-numeric values (e.g. {examples}); "
            "regression requires a numeric target."
        )
    if y.notna().sum() == 0:
        raise ValueError(f"Target column '{target_col}' has no numeric values.")
    return target_col, y.astype(float)


def select_features(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: FeatureSpec = None,
) -> tuple[list[str], list[str], dict[str, str], list[dict[str, Any]]]:
    """Choose feature columns. Returns (features, categorical, dropped {col: reason}, warnings)."""
    requested = parse_feature_cols(feature_cols)
    dropped: dict[str, str] = {}
    warns: list[dict[str, Any]] = []
    n_rows = len(df)

    if requested is not None:
        if target_col in requested:
            raise ValueError(
                f"Target column '{target_col}' is also listed as a feature column. "
                "Feature and target columns must differ."
            )
        missing = [c for c in requested if c not in df.columns]
        if missing:
            raise ValueError(
                f"Feature column(s) {missing} not found. Available columns: {list(df.columns)}"
            )
        features = list(requested)
    else:
        features = []
        for col in df.columns:
            name = str(col)
            if name == target_col:
                continue
            series = df[col]
            if is_constant(series):
                dropped[name] = "all missing" if series.isna().all() else "constant"
            elif is_id_like(name, series, n_rows):
                dropped[name] = "ID-like (nearly all values unique)"
            elif column_kind(series) in {"datetime-like", "other"}:
                dropped[name] = f"unsupported type ({column_kind(series)})"
            else:
                features.append(name)

    kept: list[str] = []
    categorical: list[str] = []
    for name in features:
        series = df[name]
        kind = column_kind(series)
        if kind in {"datetime-like", "other"}:
            if requested is None:
                continue
            dropped[name] = f"unsupported type ({kind})"
            warns.append({
                "level": "warning", "code": "unsupported_column", "column": name,
                "message": f"Column '{name}' has unsupported type ({kind}) and was dropped.",
            })
            continue
        if series.isna().all():
            dropped[name] = "all missing"
            warns.append({
                "level": "warning", "code": "all_missing_column", "column": name,
                "message": f"Column '{name}' is entirely missing and was dropped.",
            })
            continue
        kept.append(name)
        if kind == "categorical":
            categorical.append(name)

    if not kept:
        raise ValueError(
            "No usable feature columns found. Check that the CSV has feature columns besides "
            f"the target '{target_col}' and that they are not all constant or identifiers."
        )
    return kept, categorical, dropped, warns


# --------------------------------------------------------------------------- splitting


def split_sizes(n: int, test_size: float, val_size: float) -> tuple[int, int, int]:
    """Compute (n_train, n_val, n_test) keeping at least 1 row in val/test and 2 in train."""
    for name, value in (("test_size", test_size), ("val_size", val_size)):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1 (exclusive), got {value}.")
    if test_size + val_size >= 1:
        raise ValueError(f"test_size + val_size must be less than 1, got {test_size + val_size}.")
    if n < MIN_ROWS:
        raise ValueError(
            f"Need at least {MIN_ROWS} rows with a valid target to train and evaluate, got {n}."
        )
    n_test = max(1, round(n * test_size))
    n_val = max(1, round(n * val_size))
    while n - n_test - n_val < 2:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    return n - n_test - n_val, n_val, n_test


def _split_indices(n: int, test_size: float, val_size: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_train, n_val, _ = split_sizes(n, test_size, val_size)
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


# --------------------------------------------------------------------------- models


def _make_estimator(name: str, seed: int) -> Any:
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=seed)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_CHOICES)}.")


class _KerasPipeline(RegressorMixin, BaseEstimator):
    """Fitted preprocessor + Keras model with a sklearn-like predict(DataFrame) method."""

    def __init__(self, preprocessor: Any, model: Any) -> None:
        self.preprocessor = preprocessor
        self.model = model
        self.fitted_ = True

    def fit(self, X: pd.DataFrame, y: Any = None) -> _KerasPipeline:
        self.fitted_ = True
        return self  # already fitted; lets sklearn's permutation_importance accept this object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        transformed = np.asarray(self.preprocessor.transform(X), dtype=np.float32)
        return np.asarray(self.model.predict(transformed), dtype=float).reshape(-1)


def _fit_keras(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_units: tuple[int, ...],
    patience: int | None,
) -> Any:
    from datapredictor.config import ModelConfig, TrainConfig
    from datapredictor.model import build_model, train_model

    # Standardize the target so the network trains well regardless of target scale.
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train)) or 1.0
    model = build_model(X_train.shape[1], ModelConfig(hidden_units=hidden_units))
    train_model(
        model,
        X_train.astype(np.float32),
        ((y_train - y_mean) / y_std).astype(np.float32),
        TrainConfig(epochs=epochs, batch_size=batch_size, verbose=0),
        validation_data=(X_val.astype(np.float32), ((y_val - y_mean) / y_std).astype(np.float32)),
        seed=seed,
        early_stopping_patience=patience,
    )
    return _ScaledKerasModel(model, y_mean, y_std)


class _ScaledKerasModel:
    """Keras model trained on a standardized target; predict() maps back to original units."""

    def __init__(self, model: Any, y_mean: float, y_std: float) -> None:
        self.model = model
        self.y_mean = y_mean
        self.y_std = y_std

    def predict(self, X: Any, verbose: int = 0) -> np.ndarray:
        raw = np.asarray(self.model.predict(np.asarray(X, dtype=np.float32), verbose=0)).reshape(-1)
        return (raw.astype(float) * self.y_std + self.y_mean).reshape(-1, 1)

    def save(self, path: str | Path) -> None:
        self.model.save(path)


# --------------------------------------------------------------------------- verdict / importance


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.2f}"
    if magnitude >= 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.4g}"


def build_verdict(
    selected: str,
    chosen: dict[str, float | None],
    baselines: dict[str, dict[str, float | None]],
    split_name: str,
) -> str:
    """Plain-English comparison of the chosen model against the baselines."""
    rmse = chosen.get("rmse")
    dummy = baselines["dummy_mean"].get("rmse")
    ridge = baselines["linear_ridge"].get("rmse")
    where = "held-out test" if split_name == "test" else "validation"
    if rmse is None or dummy is None:
        return "Not enough evaluation rows to compare the model with the baselines."

    parts = [
        f"On the {where} split, '{selected}' has RMSE {_fmt(rmse)}, versus {_fmt(dummy)} for the "
        f"mean baseline and {_fmt(ridge)} for the ridge baseline."
    ]
    if rmse >= dummy:
        parts.append(
            "It does not beat simply predicting the average, so it has not learned a useful "
            "pattern from these features; treat its predictions with caution."
        )
    else:
        improvement = 100.0 * (dummy - rmse) / dummy if dummy else 0.0
        parts.append(f"It reduces error by {improvement:.0f}% compared with predicting the average.")
        if ridge is not None and selected != "ridge":
            if rmse > ridge:
                parts.append(
                    "However, the simpler ridge baseline is more accurate, so prefer ridge unless "
                    "you have a reason not to."
                )
            elif rmse == ridge:
                parts.append("It ties the simpler ridge baseline.")
            else:
                gain = 100.0 * (ridge - rmse) / ridge if ridge else 0.0
                parts.append(f"It also beats the ridge baseline (by {gain:.0f}%).")
    r2 = chosen.get("r2")
    if r2 is not None:
        parts.append(f"R^2 on this split is {r2:.3f}.")
    return " ".join(parts)


def _permutation_importance(
    pipeline: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    seed: int,
    split_name: str,
) -> dict[str, Any]:
    if len(X_eval) < MIN_IMPORTANCE_ROWS:
        return {
            "split": split_name,
            "scores": [],
            "note": (
                f"Permutation importance skipped: the {split_name} split has {len(X_eval)} row(s), "
                f"fewer than {MIN_IMPORTANCE_ROWS}."
            ),
        }
    result = permutation_importance(
        pipeline, X_eval, y_eval, n_repeats=10, random_state=seed,
        scoring="neg_root_mean_squared_error",
    )
    scores = [
        {"feature": str(col), "importance": float(m), "std": float(s)}
        for col, m, s in zip(X_eval.columns, result.importances_mean, result.importances_std, strict=True)
    ]
    scores.sort(key=lambda d: d["importance"], reverse=True)
    return {
        "split": split_name,
        "scores": scores,
        "note": (
            f"Increase in RMSE when a column is shuffled on the {split_name} split "
            "(higher = more important; values near zero or negative = not useful)."
        ),
    }


# --------------------------------------------------------------------------- training


def _versions(backend: str) -> dict[str, str]:
    import sklearn

    versions = {
        "datapredictor": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    if backend == "keras":
        with contextlib.suppress(importlib_metadata.PackageNotFoundError):  # pragma: no cover
            versions["tensorflow"] = importlib_metadata.version("tensorflow")
    return versions


def train_pipeline(
    data: pd.DataFrame | str | Path,
    target_col: str | None = None,
    feature_cols: FeatureSpec = None,
    *,
    backend: str = "sklearn",
    model_type: str = "auto",
    output_path: str | Path | None = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 32,
    hidden_units: tuple[int, ...] = (64, 32),
    patience: int | None = 15,
    save: bool = True,
) -> TrainResult:
    """Train, compare against baselines, evaluate honestly, and save a model bundle.

    Args:
        data: DataFrame or path to a CSV file.
        target_col: Numeric target column; defaults to the last column.
        feature_cols: Feature columns; defaults to all suitable columns except the target.
        backend: "sklearn" (default) or "keras".
        model_type: "auto", "ridge", "random_forest", "gradient_boosting", or "keras".
        output_path: Where to save the model. Defaults to model.joblib (sklearn) or model.keras.
        test_size / val_size: Fractions of all rows held out for test / validation.
        seed: Random seed for splitting and model training.
        epochs, batch_size, hidden_units, patience: Keras-only training options.

    Returns:
        TrainResult whose metadata holds metrics, baselines, warnings, importances, and the verdict.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Choose from: {', '.join(BACKENDS)}.")
    if model_type not in MODEL_CHOICES:
        raise ValueError(f"Unknown model '{model_type}'. Choose from: {', '.join(MODEL_CHOICES)}.")
    if model_type == "keras":
        backend = "keras"
    if backend == "keras" and model_type not in {"auto", "keras"}:
        raise ValueError(f"backend='keras' cannot be combined with model='{model_type}'.")
    if backend == "keras":
        model_type = "keras"
        from datapredictor.model import _import_keras, validate_hidden_units

        _import_keras()
        hidden_units = validate_hidden_units(hidden_units)

    data_path = None if isinstance(data, pd.DataFrame) else str(data)
    df = data.copy() if isinstance(data, pd.DataFrame) else read_csv_file(data)
    if df.empty:
        raise ValueError("Dataset is empty.")
    df = normalize_dataframe(df)

    target_col, y_all = _resolve_target(df, target_col)
    profile = profile_dataset(df, target_col=target_col, feature_cols=feature_cols)

    valid = y_all.notna().to_numpy()
    n_dropped_target = int((~valid).sum())
    df = df.loc[valid].reset_index(drop=True)
    y = y_all.loc[valid].to_numpy(dtype=float)

    features, categorical, dropped, feature_warnings = select_features(df, target_col, feature_cols)
    X = _prepare_features(df[features], categorical)

    train_idx, val_idx, test_idx = _split_indices(len(df), test_size, val_size, seed)
    X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    warnings_list: list[dict[str, Any]] = list(profile["warnings"]) + feature_warnings
    if n_dropped_target:
        warnings_list.append({
            "level": "info", "code": "missing_target_rows", "column": target_col,
            "message": f"Dropped {n_dropped_target} row(s) with a missing target value.",
        })
    for col, reason in dropped.items():
        if reason.startswith("unsupported"):
            warnings_list.append({
                "level": "warning", "code": "unsupported_column", "column": col,
                "message": f"Column '{col}' has {reason} and was not used.",
            })
    if min(len(val_idx), len(test_idx)) < 5 or len(df) < 50:
        warnings_list.append({
            "level": "warning", "code": "small_evaluation_split", "column": None,
            "message": (
                f"Small dataset: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)} "
                "rows. Metrics on such small splits are noisy."
            ),
        })

    preprocessor = build_preprocessor(X_train)

    def make_pipeline(estimator: Any) -> Pipeline:
        return Pipeline([("preprocess", clone(preprocessor)), ("model", estimator)])

    # Baselines, fitted on the training split only.
    baseline_pipes: dict[str, Any] = {
        "dummy_mean": DummyRegressor(strategy="mean").fit(np.zeros((len(y_train), 1)), y_train),
        "linear_ridge": make_pipeline(Ridge(alpha=1.0)).fit(X_train, y_train),
    }

    def baseline_predict(name: str, Xs: pd.DataFrame) -> np.ndarray:
        if name == "dummy_mean":
            return baseline_pipes[name].predict(np.zeros((len(Xs), 1)))
        return baseline_pipes[name].predict(Xs)

    comparison: dict[str, dict[str, Any]] = {}
    for name in baseline_pipes:
        comparison[name] = {
            "role": "baseline",
            "val": compute_regression_metrics(y_val, baseline_predict(name, X_val)),
            "test": compute_regression_metrics(y_test, baseline_predict(name, X_test)),
        }

    candidates: dict[str, Any] = {}
    keras_scaled: _ScaledKerasModel | None = None
    fitted_preprocessor: Any = None
    if backend == "keras":
        fitted_preprocessor = clone(preprocessor).fit(X_train)
        keras_scaled = _fit_keras(
            np.asarray(fitted_preprocessor.transform(X_train), dtype=np.float32), y_train,
            np.asarray(fitted_preprocessor.transform(X_val), dtype=np.float32), y_val,
            seed=seed, epochs=epochs, batch_size=batch_size,
            hidden_units=tuple(hidden_units), patience=patience,
        )
        candidates["keras"] = _KerasPipeline(fitted_preprocessor, keras_scaled)
    else:
        names = SKLEARN_MODELS if model_type == "auto" else (model_type,)
        for name in names:
            candidates[name] = make_pipeline(_make_estimator(name, seed)).fit(X_train, y_train)

    for name, pipe in candidates.items():
        comparison[name] = {
            "role": "candidate",
            "val": compute_regression_metrics(y_val, pipe.predict(X_val)),
            "test": compute_regression_metrics(y_test, pipe.predict(X_test)),
        }

    def selection_key(name: str) -> tuple[float, int]:
        rmse = comparison[name]["val"]["rmse"]
        return (float("inf") if rmse is None else round(float(rmse), 12), SIMPLICITY_ORDER[name])

    selected = min(candidates, key=selection_key)
    best = candidates[selected]

    verdict_split = "test" if len(test_idx) >= 2 else "val"
    baselines_for_verdict = {k: comparison[k][verdict_split] for k in baseline_pipes}
    verdict = build_verdict(selected, comparison[selected][verdict_split], baselines_for_verdict, verdict_split)

    importance_split = "test" if len(test_idx) >= MIN_IMPORTANCE_ROWS else "val"
    if importance_split == "test":
        importance = _permutation_importance(best, X_test, y_test, seed, "test")
    else:
        importance = _permutation_importance(best, X_val, y_val, seed, "val")

    if output_path is None:
        output_path = "model.keras" if backend == "keras" else "model.joblib"
    out = Path(output_path)
    if backend == "keras" and out.suffix != ".keras":
        out = out.with_name(out.name + ".keras")

    meta: dict[str, Any] = {
        "format_version": 1,
        "datapredictor_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": backend,
        "model_type": model_type,
        "selected_model": selected,
        "target_col": target_col,
        "feature_cols": features,
        "categorical_cols": categorical,
        "numeric_cols": [c for c in features if c not in categorical],
        "dropped_cols": dropped,
        "data_path": data_path,
        "seed": seed,
        "split": {
            "test_size": test_size, "val_size": val_size,
            "n_rows_used": len(df), "train": len(train_idx), "val": len(val_idx), "test": len(test_idx),
        },
        "metrics": {"val": comparison[selected]["val"], "test": comparison[selected]["test"]},
        "comparison": comparison,
        "verdict": verdict,
        "verdict_split": verdict_split,
        "feature_importance": importance,
        "warnings": warnings_list,
        "profile": profile,
        "versions": _versions(backend),
    }
    if backend == "keras":
        meta["keras"] = {
            "hidden_units": list(hidden_units), "epochs": epochs, "batch_size": batch_size,
            "patience": patience, "target_mean": keras_scaled.y_mean if keras_scaled else None,
            "target_std": keras_scaled.y_std if keras_scaled else None,
        }
        bundle = ModelBundle(model=keras_scaled, metadata=meta, backend="keras", preprocessor=fitted_preprocessor)
    else:
        bundle = ModelBundle(model=best, metadata=meta, backend="sklearn")

    if save:
        bundle.model_path = save_bundle(bundle, out)
    return TrainResult(bundle=bundle, metadata=meta)


# --------------------------------------------------------------------------- persistence


def metadata_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.name + ".meta.json")


def preprocessor_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.name + ".preprocessor.joblib")


def save_bundle(bundle: ModelBundle, output_path: str | Path) -> Path:
    """Save the model, its <output>.meta.json metadata, and (Keras) its preprocessor."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if bundle.backend == "keras":
        bundle.model.save(out)
        joblib.dump(bundle.preprocessor, preprocessor_path(out))
    else:
        joblib.dump(bundle.model, out)
    metadata_path(out).write_text(json.dumps(bundle.metadata, indent=2, default=_json_default))
    return out.resolve()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def load_bundle(model_path: str | Path) -> ModelBundle:
    """Load a model bundle saved by save_bundle, with a graceful fallback for legacy .keras files."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    meta_file = metadata_path(path)
    meta: dict[str, Any] = {}
    legacy = False
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Metadata file {meta_file} is not valid JSON: {exc}") from exc
    else:
        legacy = True
        warnings.warn(
            f"No metadata file {meta_file.name} found next to {path.name}; treating it as a legacy "
            "model. Pass feature columns explicitly with -f if predictions look wrong.",
            UserWarning,
            stacklevel=2,
        )

    backend = meta.get("backend") or ("keras" if path.suffix in {".keras", ".h5"} else "sklearn")
    if backend == "keras":
        from datapredictor.model import load_model

        raw = load_model(path)
        pre = None
        if not legacy:
            ppath = preprocessor_path(path)
            if not ppath.exists():
                raise FileNotFoundError(f"Preprocessor not found: {ppath}")
            pre = joblib.load(ppath)
            k = meta.get("keras", {})
            model: Any = _ScaledKerasModel(raw, float(k.get("target_mean") or 0.0), float(k.get("target_std") or 1.0))
        else:
            model = raw
        return ModelBundle(model=model, metadata=meta, backend="keras", preprocessor=pre, model_path=path, legacy=legacy)

    try:
        model = joblib.load(path)
    except Exception as exc:
        raise ValueError(f"Could not load model file {path}: {exc}") from exc
    if not hasattr(model, "predict"):
        raise ValueError(f"File {path} does not contain a trained model.")
    return ModelBundle(model=model, metadata=meta, backend="sklearn", model_path=path, legacy=legacy)


# --------------------------------------------------------------------------- prediction


def _legacy_keras_input_dim(model: Any) -> int | None:
    try:
        shape = model.inputs[0].shape
        return int(shape[-1]) if shape[-1] is not None else None
    except Exception:  # pragma: no cover - defensive
        return None


def predict_bundle(bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    """Predict with a bundle from a DataFrame containing the feature columns."""
    if bundle.backend == "keras":
        if bundle.preprocessor is None:  # legacy Keras model: raw numeric matrix
            arr = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            if np.isnan(arr).any():
                raise ValueError("Legacy Keras models need fully numeric feature columns without missing values.")
            return np.asarray(bundle.model.predict(arr, verbose=0), dtype=float).reshape(-1)
        transformed = np.asarray(bundle.preprocessor.transform(X), dtype=np.float32)
        return np.asarray(bundle.model.predict(transformed), dtype=float).reshape(-1)
    return np.asarray(bundle.model.predict(X), dtype=float).reshape(-1)


def predict_dataframe(
    bundle: ModelBundle,
    df: pd.DataFrame,
    feature_cols: FeatureSpec = None,
    predictions_only: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Score a DataFrame with a saved bundle.

    Uses the saved feature columns unless feature_cols is given, so a target column present
    in the CSV is ignored rather than fed to the model.

    Returns:
        (DataFrame, predictions). The DataFrame is the original input plus a "prediction"
        column, or just {"prediction": ...} when predictions_only is True.
    """
    requested = parse_feature_cols(feature_cols)
    saved = bundle.metadata.get("feature_cols")
    df = normalize_dataframe(df)

    if saved:
        features = list(saved)
        if requested is not None and requested != features and set(requested) != set(features):
            missing_req = [c for c in features if c not in requested]
            if missing_req:
                raise ValueError(
                    f"Feature column(s) {requested} do not match the columns this model was trained on: {features}."
                )
    elif requested is not None:
        features = requested
    else:
        target = bundle.metadata.get("target_col")
        features = [c for c in df.columns if c != target]
        if bundle.backend == "keras" and bundle.legacy:
            dim = _legacy_keras_input_dim(bundle.model)
            if dim is not None and len(features) != dim:
                numeric = [c for c in features if column_kind(df[c]) == "numeric"]
                if len(df.columns) == dim:
                    features = list(df.columns)
                elif len(numeric) == dim:
                    features = numeric
                else:
                    raise ValueError(
                        f"This legacy model expects {dim} feature column(s) but the data has "
                        f"{len(df.columns)} column(s). Pass the feature columns explicitly with -f."
                    )

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required feature column(s) {missing}. Columns in data: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError("No rows to predict.")

    X = df[features]
    categorical = bundle.metadata.get("categorical_cols")
    if categorical is None:
        categorical = [c for c in features if column_kind(X[c]) == "categorical"]
    X = _prepare_features(X, [c for c in categorical if c in X.columns])
    for col in features:
        if col not in categorical and not pd.api.types.is_numeric_dtype(X[col]) and not bundle.legacy:
            converted = pd.to_numeric(X[col], errors="coerce")
            if (converted.isna() & X[col].notna()).any():
                raise ValueError(f"Feature column '{col}' contains non-numeric values but was numeric during training.")
            X[col] = converted
    preds = predict_bundle(bundle, X)

    if predictions_only:
        return pd.DataFrame({"prediction": preds}), preds
    out = df.copy()
    out["prediction"] = preds
    return out, preds
