"""Dataset profiling and data-quality / leakage warnings."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from datapredictor.data import FeatureSpec, normalize_dataframe, parse_feature_cols

SMALL_DATASET_ROWS = 50
VERY_SMALL_DATASET_ROWS = 30
HIGH_MISSING_PCT = 20.0
ID_UNIQUE_RATIO = 0.9
ID_MIN_ROWS = 20
# 0.95 flagged legitimate predictors on the bundled housing sample (sqft vs price, r ≈ 0.950).
# Near-duplicates of the target still trip this check, and 0.99 keeps the warning for extreme cases.
LEAKAGE_CORR = 0.99

Warning_ = dict[str, Any]


def column_kind(series: pd.Series) -> str:
    """Classify a column as numeric, categorical, datetime-like, or other."""
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime-like"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if len(non_null) and not non_null.map(lambda v: isinstance(v, str)).all():
            return "other"
        return "categorical"
    return "other"


def is_id_named(name: str) -> bool:
    """Return True if a column name looks like an identifier (id, row_id, ID, customer_id...)."""
    n = str(name).strip().lower()
    return n in {"id", "index", "idx", "uuid", "guid"} or n.endswith(("_id", "-id", ".id")) or n.startswith("id_")


def is_id_like(name: str, series: pd.Series, n_rows: int) -> bool:
    """Heuristic: near-unique values in a reasonably sized dataset, and id-named or text."""
    if n_rows < ID_MIN_ROWS:
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    ratio = non_null.nunique() / len(non_null)
    if ratio < ID_UNIQUE_RATIO:
        return False
    kind = column_kind(series)
    if kind == "categorical":
        return True
    if kind == "numeric" and is_id_named(name):
        values = non_null.to_numpy(dtype=float)
        return bool(np.all(np.equal(np.mod(values, 1), 0)))
    return False


def is_constant(series: pd.Series) -> bool:
    return int(series.nunique(dropna=True)) <= 1


def _warn(level: str, code: str, column: str | None, message: str) -> Warning_:
    return {"level": level, "code": code, "column": column, "message": message}


def _round(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return None if not math.isfinite(f) else round(f, 6)


def _column_summary(name: str, series: pd.Series, n_rows: int) -> dict[str, Any]:
    kind = column_kind(series)
    missing = int(series.isna().sum())
    summary: dict[str, Any] = {
        "name": name,
        "dtype": str(series.dtype),
        "kind": kind,
        "missing": missing,
        "missing_pct": round(100.0 * missing / n_rows, 2) if n_rows else 0.0,
        "unique": int(series.nunique(dropna=True)),
    }
    if kind == "numeric":
        num = pd.to_numeric(series, errors="coerce").dropna()
        summary["min"] = _round(num.min()) if len(num) else None
        summary["median"] = _round(num.median()) if len(num) else None
        summary["max"] = _round(num.max()) if len(num) else None
    elif kind == "categorical":
        counts = series.dropna().astype(str).value_counts().head(5)
        summary["top_values"] = [{"value": str(v), "count": int(c)} for v, c in counts.items()]
    return summary


def _near_duplicate_of_target(feature: pd.Series, target: pd.Series) -> bool:
    """True if feature equals target, or equals a linear transform a*target + b (a != 0)."""
    both = pd.concat([feature, target], axis=1).dropna()
    if len(both) < 3:
        return False
    f = both.iloc[:, 0].to_numpy(dtype=float)
    t = both.iloc[:, 1].to_numpy(dtype=float)
    if np.allclose(f, t):
        return True
    if np.std(t) == 0 or np.std(f) == 0:
        return False
    a, b = np.polyfit(t, f, 1)
    return bool(a != 0 and np.allclose(f, a * t + b, rtol=1e-6, atol=1e-8))


def profile_dataset(
    df: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: FeatureSpec = None,
) -> dict[str, Any]:
    """Profile a DataFrame and collect data-quality / leakage warnings.

    Args:
        df: Dataset to profile.
        target_col: Optional target column; enables target checks and leakage detection.
        feature_cols: Optional explicit feature columns. ID-like columns are reported as
            auto-excluded when features are inferred, and warned about when passed explicitly.

    Returns:
        Dict with row/column counts, duplicate count, per-column summaries, warnings,
        and (when features are inferred) the list of ID-like columns that would be dropped.
    """
    df = normalize_dataframe(df)
    if target_col is not None:
        target_col = str(target_col).strip()
    features = parse_feature_cols(feature_cols)
    if target_col is not None and target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. Available columns: {list(df.columns)}"
        )
    if features is not None:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(
                f"Feature column(s) {missing} not found. Available columns: {list(df.columns)}"
            )

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    duplicates = int(df.duplicated().sum())
    columns = [_column_summary(str(c), df[c], n_rows) for c in df.columns]
    warnings: list[Warning_] = []

    if n_rows < VERY_SMALL_DATASET_ROWS:
        warnings.append(_warn(
            "warning", "very_small_dataset", None,
            f"Only {n_rows} rows: metrics will be very noisy; treat results as a rough sanity check.",
        ))
    elif n_rows < SMALL_DATASET_ROWS:
        warnings.append(_warn(
            "warning", "small_dataset", None,
            f"Only {n_rows} rows: held-out metrics can vary a lot between splits.",
        ))

    if duplicates > 0:
        warnings.append(_warn(
            "warning", "duplicate_rows", None,
            f"{duplicates} duplicate row(s) found; duplicates can leak between train and test splits.",
        ))

    for col in columns:
        if col["missing_pct"] >= HIGH_MISSING_PCT and col["missing"] > 0:
            warnings.append(_warn(
                "warning", "high_missingness", col["name"],
                f"Column '{col['name']}' is {col['missing_pct']}% missing.",
            ))

    if target_col is not None:
        target = df[target_col]
        tnum = pd.to_numeric(target, errors="coerce")
        if tnum.notna().sum() == 0:
            warnings.append(_warn(
                "error", "target_not_numeric", target_col,
                f"Target column '{target_col}' has no numeric values; regression needs a numeric target.",
            ))
        elif is_constant(tnum.dropna()):
            warnings.append(_warn(
                "warning", "constant_target", target_col,
                f"Target column '{target_col}' is constant; a model cannot learn variation.",
            ))

    candidates = features if features is not None else [
        str(c) for c in df.columns if c != target_col
    ]
    auto_excluded: list[str] = []
    for name in candidates:
        series = df[name]
        if is_constant(series):
            if series.isna().all():
                msg = f"Column '{name}' is entirely missing and carries no information."
            else:
                msg = f"Column '{name}' is constant and carries no information."
            if features is None:
                msg += " It is dropped automatically."
            warnings.append(_warn("warning", "constant_column", name, msg))
            continue
        if is_id_like(name, series, n_rows):
            if features is None:
                auto_excluded.append(name)
                warnings.append(_warn(
                    "info", "id_like_column", name,
                    f"Column '{name}' looks like an identifier (nearly all values unique); "
                    "it is dropped automatically unless you pass it explicitly.",
                ))
            else:
                warnings.append(_warn(
                    "warning", "id_like_column", name,
                    f"Column '{name}' looks like an identifier (nearly all values unique) but was "
                    "passed explicitly; identifiers usually do not generalize.",
                ))

    if target_col is not None:
        tnum = pd.to_numeric(df[target_col], errors="coerce")
        for name in candidates:
            series = df[name]
            if column_kind(series) != "numeric" or name in auto_excluded:
                continue
            fnum = pd.to_numeric(series, errors="coerce")
            both = pd.concat([fnum, tnum], axis=1).dropna()
            if len(both) < 3 or both.iloc[:, 0].std() == 0 or both.iloc[:, 1].std() == 0:
                continue
            corr = float(both.iloc[:, 0].corr(both.iloc[:, 1]))
            near_copy = _near_duplicate_of_target(fnum, tnum)
            if abs(corr) >= LEAKAGE_CORR or near_copy:
                msg = (
                    f"Column '{name}' is extremely correlated with target '{target_col}' "
                    f"(Pearson r = {corr:.3f}). High correlation alone is not proof of leakage, "
                    "but check that the column is not derived from or measured after the target."
                )
                if near_copy:
                    msg += " It looks like an exact or linearly rescaled copy of the target."
                warnings.append(_warn("warning", "target_leakage", name, msg))

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicate_rows": duplicates,
        "target_col": target_col,
        "columns": columns,
        "warnings": warnings,
        "auto_excluded_id_cols": auto_excluded,
    }


def format_profile_text(profile: dict[str, Any]) -> str:
    """Render a profile dict as readable plain text."""
    lines = [
        f"Rows: {profile['n_rows']}  Columns: {profile['n_cols']}  "
        f"Duplicate rows: {profile['duplicate_rows']}",
    ]
    if profile.get("target_col"):
        lines.append(f"Target: {profile['target_col']}")
    lines.append("")
    lines.append(f"{'column':<24} {'kind':<14} {'missing':>12} {'unique':>7}  summary")
    for col in profile["columns"]:
        missing = f"{col['missing']} ({col['missing_pct']}%)"
        if col["kind"] == "numeric":
            detail = f"min={col['min']} median={col['median']} max={col['max']}"
        elif col["kind"] == "categorical":
            detail = ", ".join(f"{t['value']} ({t['count']})" for t in col.get("top_values", []))
        else:
            detail = col["dtype"]
        lines.append(
            f"{col['name'][:24]:<24} {col['kind']:<14} {missing:>12} {col['unique']:>7}  {detail}"
        )
    lines.append("")
    if profile["warnings"]:
        lines.append("Warnings:")
        for w in profile["warnings"]:
            lines.append(f"  [{w['level']}] {w['code']}: {w['message']}")
    else:
        lines.append("Warnings: none")
    return "\n".join(lines)
