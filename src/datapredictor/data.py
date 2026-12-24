"""Data loading, feature-column parsing, and preparation for training and prediction."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Sequence
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

FeatureSpec = str | Sequence[str] | None

# Optional thousands separators, e.g. "1,200" or "12,345.67". Plain numbers are left to pandas.
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")


def parse_feature_cols(features: FeatureSpec) -> list[str] | None:
    """Normalize feature column input into a de-duplicated list of names.

    Accepts None, a single name, a comma-separated string ("a,b"), or a sequence
    of names where each item may itself be comma-separated (["a,b", "c"]).
    Whitespace is trimmed and duplicates are removed while preserving order.

    Returns:
        None if features is None, otherwise a list of column names.

    Raises:
        ValueError: If an entry is empty (e.g. "", "a,,b", "a,").
    """
    if features is None:
        return None
    if isinstance(features, str):
        items: Iterable[str] = [features]
    elif isinstance(features, Sequence):
        items = features
    else:
        raise ValueError(
            f"Feature columns must be a string or list of strings, got {type(features).__name__}."
        )

    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"Feature column names must be strings, got {item!r}.")
        for part in item.split(","):
            name = part.strip()
            if not name:
                raise ValueError(
                    f"Empty feature column name in {features!r}. "
                    "Use comma-separated names like 'a,b' or repeat -f for each column."
                )
            if name not in result:
                result.append(name)
    if not result:
        raise ValueError("No feature columns given. Pass at least one column name or omit -f.")
    return result


def _read_sample(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return handle.read(8192)


def _detect_delimiter_from_sample(sample: str) -> str:
    if not sample.strip():
        return ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        if dialect.delimiter in {",", ";", "\t", "|"}:
            return dialect.delimiter
    except csv.Error:
        pass
    first = sample.splitlines()[0]
    counts = {d: first.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _peek_header_from_sample(sample: str, delimiter: str) -> list[str] | None:
    if not sample.strip():
        return None
    try:
        return next(csv.reader(StringIO(sample), delimiter=delimiter), None)
    except csv.Error:
        return None


def _validate_header(header: list[str] | None, source: str) -> None:
    if not header:
        return
    stripped = [h.strip() for h in header]
    if any(name == "" for name in stripped):
        raise ValueError(f"{source} has an empty column name. Give every column a header.")
    if len(stripped) != len(set(stripped)):
        raise ValueError(f"{source} has duplicate column names. Give every column a unique header.")


def coerce_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object/string columns whose non-null values are all numeric, including thousands separators."""
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        as_str = non_null.map(lambda v: v.strip() if isinstance(v, str) else v)
        if not as_str.map(lambda v: isinstance(v, str)).all():
            continue
        cleaned = as_str.map(lambda v: v.replace(",", "") if _THOUSANDS_RE.match(v) else v)
        converted = pd.to_numeric(cleaned, errors="coerce")
        if converted.notna().all() and np.isfinite(converted.to_numpy(dtype=float)).all():
            full = series.map(
                lambda v: (
                    np.nan
                    if pd.isna(v)
                    else (v.strip().replace(",", "") if isinstance(v, str) and _THOUSANDS_RE.match(v.strip()) else v)
                )
            )
            out[col] = pd.to_numeric(full, errors="coerce")
    return out


def replace_nonfinite_with_nan(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Replace +/-inf with NaN in numeric columns. Returns (frame, columns that contained inf)."""
    out = df.copy()
    affected: list[str] = []
    for col in out.columns:
        series = out[col]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        values = pd.to_numeric(series, errors="coerce")
        inf_mask = np.isinf(values.to_numpy(dtype=float, na_value=np.nan))
        if inf_mask.any():
            affected.append(str(col))
            out[col] = values.mask(inf_mask, np.nan)
    return out, affected


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names, coerce numeric-looking strings, and turn inf into missing values."""
    if df is None or len(df.columns) == 0:
        raise ValueError("CSV has no columns.")
    out = df.copy()
    stripped = [str(c).strip() for c in out.columns]
    if any(name == "" for name in stripped):
        raise ValueError("CSV has an empty column name. Give every column a header.")
    if len(stripped) != len(set(stripped)):
        dupes = sorted({name for name in stripped if stripped.count(name) > 1})
        raise ValueError(f"CSV has duplicate column name(s) after trimming whitespace: {dupes}.")
    out.columns = stripped
    out = coerce_numeric_strings(out)
    out, _ = replace_nonfinite_with_nan(out)
    return out


def read_csv_text(text: str) -> pd.DataFrame:
    """Parse CSV text (used by the web API) with the same normalization as file reads."""
    if text is None or not str(text).strip():
        raise ValueError("CSV payload is empty.")
    delimiter = _detect_delimiter_from_sample(text[:8192])
    _validate_header(_peek_header_from_sample(text[:8192], delimiter), "CSV payload")
    try:
        df = pd.read_csv(StringIO(text), sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("CSV payload is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse CSV payload: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise ValueError("CSV payload is empty (no data rows).")
    return normalize_dataframe(df)


def read_csv_file(path: str | Path) -> pd.DataFrame:
    """Read a CSV file with friendly errors naming the path.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If path is not a file, or the file is empty or unreadable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Data path is not a file: {path}")
    try:
        sample = _read_sample(path)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Could not read CSV file {path}: {exc}") from exc
    delimiter = _detect_delimiter_from_sample(sample)
    _validate_header(_peek_header_from_sample(sample, delimiter), f"CSV file {path}")
    try:
        df = pd.read_csv(path, sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Could not read CSV file {path}: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise ValueError(f"CSV file is empty (no data rows): {path}")
    return normalize_dataframe(df)


def _missing_columns(cols: Iterable[str], df: pd.DataFrame) -> list[str]:
    return [c for c in cols if c not in df.columns]


def load_csv(
    path: str | Path,
    feature_col: FeatureSpec = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Load a CSV file and optionally validate feature/target columns.

    Args:
        path: Path to the CSV file.
        feature_col: Column name(s) for features; a comma-separated string is accepted.
            If None, all columns except target are used.
        target_col: Column name for target. If None, last column is used.

    Returns:
        DataFrame with the loaded data.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If the file is empty/unreadable or required columns are missing
            or overlap.
    """
    df = read_csv_file(path)
    features = parse_feature_cols(feature_col)

    if target_col is not None and target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in {path}. Available columns: {list(df.columns)}"
        )
    if features is not None:
        missing = _missing_columns(features, df)
        if missing:
            raise ValueError(
                f"Feature column(s) {missing} not found in {path}. Available columns: {list(df.columns)}"
            )
        effective_target = target_col if target_col is not None else str(df.columns[-1])
        if effective_target in features:
            raise ValueError(
                f"Target column '{effective_target}' is also listed as a feature column. "
                "Feature and target columns must differ."
            )

    return df


def _to_numeric(series: pd.Series, name: str, role: str) -> pd.Series:
    converted = pd.to_numeric(series, errors="coerce")
    bad = converted.isna() & series.notna()
    if bad.any():
        examples = series[bad].astype(str).unique()[:3].tolist()
        raise ValueError(
            f"{role} column '{name}' contains non-numeric values (e.g. {examples}). "
            "Only numeric values are supported here."
        )
    return converted


def prepare_xy(
    df: pd.DataFrame,
    feature_col: FeatureSpec = None,
    target_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split DataFrame into numeric feature matrix X and target vector y.

    This is the low-level numeric path kept for backward compatibility; it does not
    impute or encode. For messy CSVs use datapredictor.pipeline.train_pipeline.

    Args:
        df: DataFrame with features and target.
        feature_col: Column name(s) for features. If None, all columns except target.
        target_col: Column name for target. If None, last column.

    Returns:
        (X, y) as float32 numpy arrays. X is 2D, y is 1D.

    Raises:
        ValueError: If columns are missing/overlapping, or values are non-numeric or missing.
    """
    df = normalize_dataframe(df)
    if target_col is not None:
        target_col = str(target_col).strip()
    if len(df.columns) == 0:
        raise ValueError("DataFrame has no columns.")
    if target_col is None:
        target_col = str(df.columns[-1])
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. Available columns: {list(df.columns)}"
        )

    features = parse_feature_cols(feature_col)
    if features is None:
        features = [str(c) for c in df.columns if c != target_col]
    if target_col in features:
        raise ValueError(
            f"Target column '{target_col}' is also listed as a feature column. "
            "Feature and target columns must differ."
        )
    missing = _missing_columns(features, df)
    if missing:
        raise ValueError(
            f"Feature column(s) {missing} not found. Available columns: {list(df.columns)}"
        )
    if not features:
        raise ValueError("No feature columns available besides the target column.")

    y_series = _to_numeric(df[target_col], target_col, "Target")
    if y_series.isna().all():
        raise ValueError(f"Target column '{target_col}' has no numeric values.")
    if y_series.isna().any():
        raise ValueError(
            f"Target column '{target_col}' has {int(y_series.isna().sum())} missing value(s). "
            "Remove or fill them first."
        )

    columns = []
    for col in features:
        s = _to_numeric(df[col], str(col), "Feature")
        if s.isna().any():
            raise ValueError(
                f"Feature column '{col}' has {int(s.isna().sum())} missing value(s). "
                "Remove or fill them, or use the pipeline which imputes missing values."
            )
        columns.append(s.to_numpy(dtype=np.float32))

    X = np.column_stack(columns).astype(np.float32)
    y = y_series.to_numpy(dtype=np.float32)
    return X, y
