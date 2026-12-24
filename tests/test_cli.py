"""CLI tests using Typer's CliRunner."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from datapredictor.cli import app, parse_hidden_units

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
HOUSING = EXAMPLES / "housing_sample.csv"
runner = CliRunner()


@pytest.fixture
def messy_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    n = 100
    sqft = rng.uniform(600, 3000, n)
    beds = rng.integers(1, 5, n)
    hood = rng.choice(["A", "B"], n)
    price = 40000 + 150 * sqft + 8000 * beds + (hood == "B") * 30000 + rng.normal(0, 8000, n)
    df = pd.DataFrame({"id": np.arange(n), "sqft": sqft, "bedrooms": beds, "neighborhood": hood, "price": price})
    df.loc[:4, "sqft"] = np.nan
    p = tmp_path / "messy.csv"
    df.to_csv(p, index=False)
    return p


# ------------------------------------------------------------------ parse_hidden_units


def test_parse_hidden_units_ok() -> None:
    assert parse_hidden_units("64,32") == (64, 32)
    assert parse_hidden_units(" 8 ") == (8,)


@pytest.mark.parametrize("value", ["64,a", "", "0", "-5", "64,", "1.5"])
def test_parse_hidden_units_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="hidden"):
        parse_hidden_units(value)


# ------------------------------------------------------------------ profile


def test_profile_text_and_json() -> None:
    r = runner.invoke(app, ["profile", str(HOUSING), "--target", "price"])
    assert r.exit_code == 0, r.output
    assert "Rows: 72" in r.output and "Warnings" in r.output
    r = runner.invoke(app, ["profile", str(HOUSING), "--target", "price", "--format", "json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["n_rows"] == 72
    assert "id" in data["auto_excluded_id_cols"]


def test_profile_errors(tmp_path: Path) -> None:
    r = runner.invoke(app, ["profile", str(tmp_path / "missing.csv")])
    assert r.exit_code == 1 and "not found" in r.output
    r = runner.invoke(app, ["profile", str(HOUSING), "--target", "nope"])
    assert r.exit_code == 1 and "nope" in r.output
    r = runner.invoke(app, ["profile", str(HOUSING), "--format", "xml"])
    assert r.exit_code == 1


# ------------------------------------------------------------------ train


def test_train_auto(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "model.joblib"
    r = runner.invoke(app, ["train", str(messy_csv), "--target", "price", "--output", str(out)])
    assert r.exit_code == 0, r.output
    assert "Validation" in r.output and "Test" in r.output
    assert "dummy_mean" in r.output and "linear_ridge" in r.output
    assert "Verdict:" in r.output
    assert "Final metrics" not in r.output
    assert out.exists() and (tmp_path / "model.joblib.meta.json").exists()
    meta = json.loads((tmp_path / "model.joblib.meta.json").read_text())
    assert "id" not in meta["feature_cols"]


def test_train_multi_feature_comma_and_repeated(messy_csv: Path, tmp_path: Path) -> None:
    for i, flags in enumerate([["-f", "sqft,bedrooms"], ["-f", "sqft", "-f", "bedrooms"]]):
        out = tmp_path / f"m{i}.joblib"
        r = runner.invoke(app, ["train", str(messy_csv), "--target", "price", *flags, "-o", str(out)])
        assert r.exit_code == 0, r.output
        meta = json.loads((tmp_path / f"m{i}.joblib.meta.json").read_text())
        assert meta["feature_cols"] == ["sqft", "bedrooms"]


def test_train_reports(messy_csv: Path, tmp_path: Path) -> None:
    html = tmp_path / "report.html"
    md = tmp_path / "report.md"
    for rep in (html, md):
        r = runner.invoke(
            app, ["train", str(messy_csv), "-t", "price", "-o", str(tmp_path / "m.joblib"), "--report", str(rep)]
        )
        assert r.exit_code == 0, r.output
        assert rep.exists()
    assert html.read_text().startswith("<!DOCTYPE html>")
    assert md.read_text().startswith("# DataPredictor report")


def test_train_small_sample(tmp_path: Path) -> None:
    r = runner.invoke(
        app, ["train", str(EXAMPLES / "sample_data.csv"), "--target", "y", "-o", str(tmp_path / "small.joblib")]
    )
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["predict", str(tmp_path / "small.joblib"), "--data", str(EXAMPLES / "sample_data.csv")])
    assert r.exit_code == 0, r.output
    assert "prediction" in r.output


def test_train_keras_backend(messy_csv: Path, tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    r = runner.invoke(
        app,
        ["train", str(messy_csv), "-t", "price", "--backend", "keras", "--epochs", "20", "-o", str(tmp_path / "k")],
    )
    assert r.exit_code == 0, r.output
    assert (tmp_path / "k.keras").exists()
    r = runner.invoke(app, ["predict", str(tmp_path / "k.keras"), "--data", str(messy_csv)])
    assert r.exit_code == 0, r.output


@pytest.mark.parametrize(
    "args",
    [
        ["--hidden", "64,a"],
        ["--hidden", ""],
        ["--hidden", "0"],
        ["--target", "unknown_target"],
        ["-f", "no_such_col"],
        ["-f", "price"],
        ["--backend", "torch"],
        ["--model", "svm"],
    ],
)
def test_train_error_cases(messy_csv: Path, tmp_path: Path, args: list[str]) -> None:
    base = ["train", str(messy_csv), "--target", "price", "-o", str(tmp_path / "m.joblib")]
    if "--target" in args:
        base = ["train", str(messy_csv), "-o", str(tmp_path / "m.joblib")]
    r = runner.invoke(app, [*base, *args])
    assert r.exit_code == 1, r.output
    assert "Error:" in r.output
    assert "Traceback" not in r.output


def test_train_missing_file(tmp_path: Path) -> None:
    r = runner.invoke(app, ["train", str(tmp_path / "missing.csv"), "--target", "y"])
    assert r.exit_code == 1 and "Error:" in r.output and "missing.csv" in r.output


# ------------------------------------------------------------------ evaluate & predict


@pytest.fixture
def trained(messy_csv: Path, tmp_path: Path) -> Path:
    out = tmp_path / "model.joblib"
    r = runner.invoke(app, ["train", str(messy_csv), "--target", "price", "--output", str(out)])
    assert r.exit_code == 0, r.output
    return out


def test_evaluate(trained: Path, messy_csv: Path) -> None:
    r = runner.invoke(app, ["evaluate", str(trained), "--data", str(messy_csv)])
    assert r.exit_code == 0, r.output
    assert "RMSE" in r.output
    r = runner.invoke(app, ["evaluate", str(trained), "--data", str(messy_csv), "--target", "price", "--format", "json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert {"mae", "rmse", "r2"} <= set(data)
    # Old positional form still works.
    r = runner.invoke(app, ["evaluate", str(trained), str(messy_csv)])
    assert r.exit_code == 0, r.output


def test_evaluate_errors(trained: Path, messy_csv: Path, tmp_path: Path) -> None:
    r = runner.invoke(app, ["evaluate", str(trained)])
    assert r.exit_code == 1 and "Error:" in r.output
    r = runner.invoke(app, ["evaluate", str(trained), "--data", str(messy_csv), "--target", "nope"])
    assert r.exit_code == 1 and "nope" in r.output
    r = runner.invoke(app, ["evaluate", str(tmp_path / "nope.joblib"), "--data", str(messy_csv)])
    assert r.exit_code == 1 and "not found" in r.output


def test_predict_with_target_present_preserves_id(trained: Path, messy_csv: Path, tmp_path: Path) -> None:
    r = runner.invoke(app, ["predict", str(trained), "--data", str(messy_csv)])
    assert r.exit_code == 0, r.output
    header = r.output.strip().splitlines()[0]
    assert header.split(",") == ["id", "sqft", "bedrooms", "neighborhood", "price", "prediction"]

    out = tmp_path / "preds.csv"
    r = runner.invoke(app, ["predict", str(trained), "--data", str(messy_csv), "--output", str(out)])
    assert r.exit_code == 0, r.output
    preds = pd.read_csv(out)
    assert "id" in preds.columns and len(preds) == 100

    r = runner.invoke(app, ["predict", str(trained), "--data", str(messy_csv), "--format", "json"])
    assert r.exit_code == 0, r.output
    records = json.loads(r.output)
    assert len(records) == 100 and "prediction" in records[0] and "id" in records[0]

    r = runner.invoke(app, ["predict", str(trained), "--data", str(messy_csv), "--predictions-only"])
    assert r.exit_code == 0 and r.output.strip().splitlines()[0] == "prediction"


def test_predict_errors(trained: Path, messy_csv: Path, tmp_path: Path) -> None:
    r = runner.invoke(app, ["predict", str(trained), "--data", str(tmp_path / "missing.csv")])
    assert r.exit_code == 1 and "Error:" in r.output
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"bedrooms": [1]}).to_csv(bad, index=False)
    r = runner.invoke(app, ["predict", str(trained), "--data", str(bad)])
    assert r.exit_code == 1 and "sqft" in r.output
    r = runner.invoke(app, ["predict", str(trained), "--data", str(messy_csv), "--format", "xml"])
    assert r.exit_code == 1


def test_predict_interactive_stdin(trained: Path) -> None:
    # Saved features: sqft, bedrooms, neighborhood (id dropped).
    r = runner.invoke(app, ["predict", str(trained)], input="1500\n3\nA\n2000\n4\nB\n")
    assert r.exit_code == 0, r.output
    lines = r.output.strip().splitlines()
    assert lines[0].endswith("prediction") and len(lines) == 3


def test_predict_interactive_bad_number(trained: Path) -> None:
    r = runner.invoke(app, ["predict", str(trained)], input="abc\n3\nA\n")
    assert r.exit_code == 1 and "Error:" in r.output
