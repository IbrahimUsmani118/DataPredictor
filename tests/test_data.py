"""Tests for data loading, feature parsing, preparation, and profiling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapredictor.data import (
    load_csv,
    parse_feature_cols,
    prepare_xy,
    read_csv_file,
    read_csv_text,
)
from datapredictor.quality import format_profile_text, profile_dataset


def _write(tmp_path: Path, text: str, name: str = "data.csv") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


# ------------------------------------------------------------------ parse_feature_cols


def test_parse_feature_cols_none() -> None:
    assert parse_feature_cols(None) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("a", ["a"]),
        ("a,b", ["a", "b"]),
        (" a , b ", ["a", "b"]),
        (["a", "b"], ["a", "b"]),
        (["a,b", "c"], ["a", "b", "c"]),
        (("b", "a"), ["b", "a"]),
        ("b,a,b", ["b", "a"]),
    ],
)
def test_parse_feature_cols_variants(value: object, expected: list[str]) -> None:
    assert parse_feature_cols(value) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "a,,b", "a,", ",", ["a", ""]])
def test_parse_feature_cols_rejects_empty(value: object) -> None:
    with pytest.raises(ValueError, match=r"[Ee]mpty|No feature"):
        parse_feature_cols(value)  # type: ignore[arg-type]


# ------------------------------------------------------------------ load_csv


def test_load_csv_basic(tmp_path: Path) -> None:
    df = load_csv(_write(tmp_path, "x,y\n1,2\n3,4\n"))
    assert len(df) == 2
    assert list(df.columns) == ["x", "y"]
    np.testing.assert_array_equal(df["x"].values, [1, 3])


def test_load_csv_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    with pytest.raises(FileNotFoundError, match="nope.csv"):
        load_csv(missing)


def test_load_csv_empty_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        load_csv(_write(tmp_path, ""))


def test_load_csv_header_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        load_csv(_write(tmp_path, "x,y\n"))


def test_load_csv_multi_feature_list_and_comma_string(tmp_path: Path) -> None:
    p = _write(tmp_path, "a,b,c,y\n1,2,3,4\n")
    assert list(load_csv(p, feature_col=["a", "b"], target_col="y").columns) == ["a", "b", "c", "y"]
    assert len(load_csv(p, feature_col="a,b", target_col="y")) == 1


def test_load_csv_target_overlap_list(tmp_path: Path) -> None:
    p = _write(tmp_path, "a,b,y\n1,2,3\n")
    with pytest.raises(ValueError, match="'y' is also listed as a feature"):
        load_csv(p, feature_col=["a", "y"], target_col="y")
    with pytest.raises(ValueError, match="also listed"):
        load_csv(p, feature_col="a,y", target_col="y")


def test_load_csv_target_overlap_with_default_target(tmp_path: Path) -> None:
    p = _write(tmp_path, "a,b,y\n1,2,3\n")
    with pytest.raises(ValueError, match="also listed"):
        load_csv(p, feature_col=["a", "y"])


def test_load_csv_missing_columns(tmp_path: Path) -> None:
    p = _write(tmp_path, "a,b,y\n1,2,3\n")
    with pytest.raises(ValueError, match="Target column 'zzz' not found"):
        load_csv(p, target_col="zzz")
    with pytest.raises(ValueError, match=r"Feature column\(s\) \['qq'\] not found"):
        load_csv(p, feature_col=["a", "qq"], target_col="y")


# ------------------------------------------------------------------ prepare_xy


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
    np.testing.assert_array_equal(X.flatten(), [1.0, 2.0])


def test_prepare_xy_comma_features() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "y": [5.0, 6.0]})
    X, _ = prepare_xy(df, feature_col="a,b", target_col="y")
    assert X.shape == (2, 2)


def test_prepare_xy_non_numeric_feature() -> None:
    df = pd.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Feature column 'x' contains non-numeric"):
        prepare_xy(df, target_col="y")


def test_prepare_xy_missing_values() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan], "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match="missing"):
        prepare_xy(df, target_col="y")


def test_prepare_xy_non_numeric_target() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0], "y": ["low", "high"]})
    with pytest.raises(ValueError, match="Target column 'y' contains non-numeric"):
        prepare_xy(df, target_col="y")


def test_prepare_xy_all_null_target() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [np.nan, np.nan]})
    with pytest.raises(ValueError, match="no numeric values"):
        prepare_xy(df, target_col="y")


def test_prepare_xy_missing_target_column() -> None:
    with pytest.raises(ValueError, match="Target column 'zz' not found"):
        prepare_xy(pd.DataFrame({"x": [1.0]}), target_col="zz")


# ------------------------------------------------------------------ profile_dataset


def _codes(profile: dict) -> set[str]:
    return {w["code"] for w in profile["warnings"]}


def _messy(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "x": x,
        "cat": rng.choice(["a", "b", "c"], size=n),
        "const": 1,
        "mostly_missing": [np.nan] * (n // 2) + list(rng.normal(size=n - n // 2)),
        "y": 3 * x + rng.normal(scale=0.1, size=n),
    })
    return df


def test_profile_basic_structure() -> None:
    df = _messy()
    p = profile_dataset(df, target_col="y")
    assert p["n_rows"] == 60 and p["n_cols"] == 6
    kinds = {c["name"]: c["kind"] for c in p["columns"]}
    assert kinds["x"] == "numeric" and kinds["cat"] == "categorical"
    x_summary = next(c for c in p["columns"] if c["name"] == "x")
    assert {"min", "median", "max"} <= set(x_summary)
    cat_summary = next(c for c in p["columns"] if c["name"] == "cat")
    assert cat_summary["top_values"]
    for w in p["warnings"]:
        assert set(w) == {"level", "code", "column", "message"}
    assert "Rows: 60" in format_profile_text(p)


def test_profile_warnings() -> None:
    df = _messy()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    p = profile_dataset(df, target_col="y")
    codes = _codes(p)
    assert {"high_missingness", "duplicate_rows", "constant_column", "id_like_column", "target_leakage"} <= codes
    assert p["auto_excluded_id_cols"] == ["id"]


def test_profile_id_explicit_is_warning() -> None:
    p = profile_dataset(_messy(), target_col="y", feature_cols=["id", "x"])
    id_warn = [w for w in p["warnings"] if w["code"] == "id_like_column"]
    assert id_warn and id_warn[0]["level"] == "warning"


def test_profile_small_dataset() -> None:
    df = pd.DataFrame({"x": range(11), "y": range(11)})
    assert "very_small_dataset" in _codes(profile_dataset(df, target_col="y"))
    df40 = pd.DataFrame({"x": range(40), "y": [i * 2 for i in range(40)]})
    assert "small_dataset" in _codes(profile_dataset(df40, target_col="y"))


def test_profile_leakage_near_duplicate_target() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=80)
    df = pd.DataFrame({"x": rng.normal(size=80), "copy": y * 2 + 1, "y": y})
    p = profile_dataset(df, target_col="y")
    leak = [w for w in p["warnings"] if w["code"] == "target_leakage"]
    assert [w["column"] for w in leak] == ["copy"]
    assert "copy of the target" in leak[0]["message"]


def test_profile_unknown_columns() -> None:
    with pytest.raises(ValueError, match="Target column 'zz'"):
        profile_dataset(pd.DataFrame({"x": [1]}), target_col="zz")
    with pytest.raises(ValueError, match="not found"):
        profile_dataset(pd.DataFrame({"x": [1]}), feature_cols=["zz"])


def test_read_csv_strips_headers_and_rejects_duplicates(tmp_path: Path) -> None:
    df = read_csv_file(_write(tmp_path, " x , y \n1,2\n3,4\n"))
    assert list(df.columns) == ["x", "y"]
    with pytest.raises(ValueError, match="duplicate"):
        read_csv_file(_write(tmp_path, "a,a,y\n1,2,3\n4,5,6\n", name="dup.csv"))


def test_read_csv_semicolon_and_thousands(tmp_path: Path) -> None:
    df = read_csv_file(_write(tmp_path, "x;y\n1;2\n3;4\n", name="semi.csv"))
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 2
    framed = read_csv_text('sqft,price\n"1,200",250000\n"1,350",270000\n')
    assert framed["sqft"].tolist() == [1200, 1350]


def test_inf_becomes_missing_and_json_safe() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf, 4.0], "y": [1.0, 2.0, 3.0, 4.0]})
    profile = profile_dataset(df, target_col="y")
    x = next(c for c in profile["columns"] if c["name"] == "x")
    assert x["missing"] == 1
    assert x["max"] == 4.0
    import json

    json.dumps(profile, allow_nan=False)


def test_housing_sqft_is_not_flagged_as_leakage() -> None:
    housing = Path(__file__).resolve().parent.parent / "examples" / "housing_sample.csv"
    profile = profile_dataset(pd.read_csv(housing), target_col="price")
    leak_cols = [w["column"] for w in profile["warnings"] if w["code"] == "target_leakage"]
    assert "sqft" not in leak_cols
