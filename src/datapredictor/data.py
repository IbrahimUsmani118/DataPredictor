"""Data loading and preparation for training and prediction."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(
    path: str | Path,
    feature_col: str | list[str] | None = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Load a CSV file and optionally select feature/target columns.

    Args:
        path: Path to the CSV file.
        feature_col: Column name(s) for features. If None, all columns except target are used.
        target_col: Column name for target. If None, last column is used.

    Returns:
        DataFrame with the loaded data.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("CSV file is empty")

    if target_col is not None and target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in {list(df.columns)}")
    if feature_col is not None and target_col == feature_col:
        raise ValueError("Feature and target columns must differ.")
    if feature_col is not None:
        cols = [feature_col] if isinstance(feature_col, str) else list(feature_col)
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"Feature column '{c}' not in {list(df.columns)}")

    return df


def prepare_xy(
    df: pd.DataFrame,
    feature_col: str | list[str] | None = None,
    target_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split DataFrame into feature matrix X and target vector y.

    Args:
        df: DataFrame with features and target.
        feature_col: Column name(s) for features. If None, all columns except target.
        target_col: Column name for target. If None, last column.

    Returns:
        (X, y) as numpy arrays. X is 2D, y is 1D.
    """
    if target_col is None:
        target_col = df.columns[-1]
    if feature_col is None:
        feature_col = [c for c in df.columns if c != target_col]
    if isinstance(feature_col, str):
        feature_col = [feature_col]

    X = df[feature_col].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X, y
