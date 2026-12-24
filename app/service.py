"""Stateless helpers for the DataPredictor web API.

CSV payloads are parsed in memory and discarded after the request. Client-supplied
pickle/joblib bytes are never accepted or deserialized.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datapredictor import __version__  # noqa: E402
from datapredictor.data import parse_feature_cols, read_csv_text  # noqa: E402
from datapredictor.pipeline import predict_dataframe, train_pipeline  # noqa: E402
from datapredictor.quality import column_kind, profile_dataset  # noqa: E402
from datapredictor.report import render_html_report  # noqa: E402

MAX_BYTES = 4 * 1024 * 1024
MAX_ROWS = 20_000
EXAMPLES = ROOT / "examples"
SAMPLE_FILES = {
    "housing_sample": {
        "filename": "housing_sample.csv",
        "title": "Housing prices",
        "suggested_target": "price",
        "description": "72 homes with numeric features, a neighborhood category, missing ages, and an id column.",
    },
    "sample_data": {
        "filename": "sample_data.csv",
        "title": "Tiny linear sample",
        "suggested_target": "y",
        "description": "11-row legacy example with a single numeric feature x and target y.",
    },
}
WEB_MODELS = ("auto", "ridge", "random_forest", "gradient_boosting")


class ApiError(ValueError):
    """User-facing 4xx error with a clean message."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def jsonable(value: Any) -> Any:
    """Convert numpy/pandas values into strict JSON (no NaN/Inf)."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if not math.isfinite(f) else f
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def enforce_limits(raw: bytes | str, df: pd.DataFrame | None = None) -> None:
    size = len(raw.encode("utf-8") if isinstance(raw, str) else raw)
    if size > MAX_BYTES:
        raise ApiError(f"CSV payload is {size} bytes; the limit is {MAX_BYTES} bytes (4 MB).", 413)
    if df is not None and len(df) > MAX_ROWS:
        raise ApiError(f"CSV has {len(df)} rows; the limit is {MAX_ROWS} rows.", 413)


def parse_csv_payload(text: str | None, *, label: str = "CSV") -> pd.DataFrame:
    if text is None or not str(text).strip():
        raise ApiError(f"{label} payload is empty.")
    raw = str(text)
    enforce_limits(raw)
    try:
        df = read_csv_text(raw)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    enforce_limits(raw, df)
    return df


def sample_catalog() -> list[dict[str, Any]]:
    items = []
    for sample_id, meta in SAMPLE_FILES.items():
        path = EXAMPLES / meta["filename"]
        text = path.read_text(encoding="utf-8")
        df = parse_csv_payload(text, label=meta["filename"])
        items.append({
            "id": sample_id,
            "filename": meta["filename"],
            "title": meta["title"],
            "description": meta["description"],
            "suggested_target": meta["suggested_target"],
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "columns": [str(c) for c in df.columns],
            "csv": text,
        })
    return items


def _as_feature_list(features: Any) -> list[str] | None:
    if features is None or features == "" or features == []:
        return None
    try:
        return parse_feature_cols(features)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc


def _clean_model(model: str | None) -> str:
    name = (model or "auto").strip() or "auto"
    if name not in WEB_MODELS:
        raise ApiError(f"Unknown model '{name}'. Choose from: {', '.join(WEB_MODELS)}.")
    return name


def _clean_target(df: pd.DataFrame, target: str | None) -> str:
    if target is None or str(target).strip() == "":
        return str(df.columns[-1])
    name = str(target).strip()
    if name not in df.columns:
        raise ApiError(f"Target column '{name}' not found. Available columns: {list(df.columns)}")
    return name


def profile_frame(df: pd.DataFrame, target: str | None = None, features: Any = None) -> dict[str, Any]:
    target_col = None if target in (None, "") else _clean_target(df, target)
    try:
        profile = profile_dataset(df, target_col=target_col, feature_cols=_as_feature_list(features))
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    kinds: dict[str, int] = {}
    missing_total = 0
    for col in profile["columns"]:
        kinds[col["kind"]] = kinds.get(col["kind"], 0) + 1
        missing_total += int(col["missing"])
    profile["dtype_breakdown"] = kinds
    profile["missing_cells"] = missing_total
    profile["suggested_target"] = target_col or str(df.columns[-1])
    profile["columns_list"] = [str(c) for c in df.columns]
    return jsonable(profile)


def _defaults_for_schema(df: pd.DataFrame, feature_cols: list[str], categorical: list[str]) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    cat = set(categorical)
    for col in feature_cols:
        series = df[col]
        if col in cat or column_kind(series) == "categorical":
            mode = series.dropna().astype(str).mode()
            defaults[col] = None if mode.empty else str(mode.iloc[0])
        else:
            num = pd.to_numeric(series, errors="coerce")
            median = num.median()
            defaults[col] = None if pd.isna(median) else float(median)
    return defaults


def train_frame(
    df: pd.DataFrame,
    *,
    target: str | None,
    features: Any = None,
    model: str | None = "auto",
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.2,
) -> dict[str, Any]:
    target_col = _clean_target(df, target)
    model_type = _clean_model(model)
    try:
        result = train_pipeline(
            df,
            target_col=target_col,
            feature_cols=_as_feature_list(features),
            backend="sklearn",
            model_type=model_type,
            test_size=float(test_size),
            val_size=float(val_size),
            seed=int(seed),
            save=False,
        )
    except (ValueError, TypeError) as exc:
        raise ApiError(str(exc)) from exc
    meta = result.metadata
    html = render_html_report(meta)
    schema = {
        "target_col": meta["target_col"],
        "feature_cols": meta["feature_cols"],
        "categorical_cols": meta["categorical_cols"],
        "numeric_cols": meta["numeric_cols"],
        "dropped_cols": meta["dropped_cols"],
        "defaults": _defaults_for_schema(df, meta["feature_cols"], meta["categorical_cols"]),
        "id_cols": [c for c, reason in (meta.get("dropped_cols") or {}).items() if str(reason).startswith("ID-like")],
    }
    payload = {
        "version": __version__,
        "selected_model": meta["selected_model"],
        "backend": meta["backend"],
        "target_col": meta["target_col"],
        "feature_cols": meta["feature_cols"],
        "metrics": meta["metrics"],
        "comparison": meta["comparison"],
        "verdict": meta["verdict"],
        "verdict_split": meta.get("verdict_split"),
        "warnings": meta["warnings"],
        "feature_importance": meta["feature_importance"],
        "split": meta["split"],
        "dropped_cols": meta["dropped_cols"],
        "profile": meta.get("profile"),
        "html_report": html,
        "schema": schema,
        "seed": meta["seed"],
    }
    return jsonable(payload)


def _rows_to_frame(rows: Any) -> pd.DataFrame:
    if not isinstance(rows, list) or not rows:
        raise ApiError("Provide a non-empty 'rows' list or a scoring CSV.")
    if not all(isinstance(row, dict) for row in rows):
        raise ApiError("Each scoring row must be a JSON object of column values.")
    if len(rows) > MAX_ROWS:
        raise ApiError(f"Scoring payload has {len(rows)} rows; the limit is {MAX_ROWS} rows.", 413)
    return pd.DataFrame(rows)


def predict_frame(
    train_df: pd.DataFrame,
    *,
    target: str | None,
    features: Any = None,
    model: str | None = "auto",
    seed: int = 42,
    rows: Any = None,
    score_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    target_col = _clean_target(train_df, target)
    model_type = _clean_model(model)
    try:
        result = train_pipeline(
            train_df,
            target_col=target_col,
            feature_cols=_as_feature_list(features),
            backend="sklearn",
            model_type=model_type,
            seed=int(seed),
            save=False,
        )
    except (ValueError, TypeError) as exc:
        raise ApiError(str(exc)) from exc
    if score_df is None:
        score_df = _rows_to_frame(rows)
    if score_df.empty:
        raise ApiError("No rows to score.")
    enforce_limits(score_df.to_csv(index=False), score_df)
    try:
        out, preds = predict_dataframe(result.bundle, score_df)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    records = json.loads(out.to_json(orient="records"))
    csv_text = out.to_csv(index=False)
    meta = result.metadata
    schema = {
        "target_col": meta["target_col"],
        "feature_cols": meta["feature_cols"],
        "categorical_cols": meta["categorical_cols"],
        "numeric_cols": meta["numeric_cols"],
        "dropped_cols": meta["dropped_cols"],
        "defaults": _defaults_for_schema(train_df, meta["feature_cols"], meta["categorical_cols"]),
        "id_cols": [c for c, reason in (meta.get("dropped_cols") or {}).items() if str(reason).startswith("ID-like")],
    }
    return {
        "n_rows": int(len(out)),
        "columns": [str(c) for c in out.columns],
        "rows": jsonable(records),
        "csv": csv_text,
        "predictions": jsonable(preds.tolist()),
        "model": {
            "selected_model": meta["selected_model"],
            "target_col": meta["target_col"],
            "feature_cols": meta["feature_cols"],
            "schema": schema,
        },
    }
