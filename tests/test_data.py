"""Tests for data loading and preparation."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapredictor.data import load_csv, prepare_xy


def test_load_csv_basic() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("x,y\n1,2\n3,4\n")
        path = Path(f.name)
    try:
        df = load_csv(path)
        assert len(df) == 2
        assert list(df.columns) == ["x", "y"]
        np.testing.assert_array_equal(df["x"].values, [1, 3])
        np.testing.assert_array_equal(df["y"].values, [2, 4])
    finally:
        path.unlink(missing_ok=True)


def test_load_csv_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_csv("/nonexistent/file.csv")


def test_prepare_xy_defaults() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "target": [5.0, 6.0]})
    X, y = prepare_xy(df)
    assert X.shape == (2, 2)
    assert y.shape == (2,)
    np.testing.assert_array_equal(y, [5.0, 6.0])


def test_prepare_xy_explicit_cols() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [10.0, 20.0]})
    X, y = prepare_xy(df, feature_col="x", target_col="y")
    assert X.shape == (2, 1)
    assert y.shape == (2,)
    np.testing.assert_array_equal(X.flatten(), [1.0, 2.0])
    np.testing.assert_array_equal(y, [10.0, 20.0])
