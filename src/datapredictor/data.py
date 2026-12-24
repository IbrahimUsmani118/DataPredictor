"""Data loading, feature-column parsing, and preparation for training and prediction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

FeatureSpec = str | Sequence[str] | None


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
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Could not read CSV file {path}: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise ValueError(f"CSV file is empty (no data rows): {path}")
    return df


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
