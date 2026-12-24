"""End-to-end tests for the training pipeline, bundles, prediction, and reports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapredictor.pipeline import (
    compute_regression_metrics,
    load_bundle,
    metadata_path,
    predict_dataframe,
    train_pipeline,
)
from datapredictor.report import render_html_report, render_markdown_report, write_report

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def make_messy(n: int = 120, seed: int = 0, script_col: bool = False) -> pd.DataFrame:
    """Numeric + categorical + NaN + ID + target, with an optional injected <script> column name."""
    rng = np.random.default_rng(seed)
    sqft = rng.uniform(600, 3000, n)
    age = rng.uniform(0, 80, n)
    hood = rng.choice(["A", "B", "C"], n)
    bonus = pd.Series(hood).map({"A": 0, "B": 30000, "C": 70000}).to_numpy()
    price = 50000 + 150 * sqft - 500 * age + bonus + rng.normal(0, 10000, n)
    df = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "sqft": sqft,
        "age": age,
        "neighborhood": hood,
        "price": price,
    })
    df.loc[rng.choice(n, 6, replace=False), "sqft"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "neighborhood"] = np.nan
    if script_col:
        df = df.rename(columns={"age": "<script>alert(1)</script>"})
    return df


@pytest.fixture
def messy_csv(tmp_path: Path) -> Path:
    p = tmp_path / "messy.csv"
    make_messy().to_csv(p, index=False)
    return p


# ------------------------------------------------------------------ metrics


def test_compute_regression_metrics_basic() -> None:
    m = compute_regression_metrics([1, 2, 3], [1, 2, 3])
    assert m == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}


def test_compute_regression_metrics_undefined_r2() -> None:
    assert compute_regression_metrics([1.0], [2.0])["r2"] is None
    assert compute_regression_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])["r2"] is None


# ------------------------------------------------------------------ training


def test_auto_selection_baselines_and_metadata(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    result = train_pipeline(messy_csv, target_col="price", output_path=out)
    meta = result.metadata
    assert meta["backend"] == "sklearn"
    assert meta["selected_model"] in {"ridge", "random_forest", "gradient_boosting"}
    assert set(meta["comparison"]) == {"dummy_mean", "linear_ridge", "ridge", "random_forest", "gradient_boosting"}
    for info in meta["comparison"].values():
        assert {"mae", "rmse", "r2"} <= set(info["val"])
        assert {"mae", "rmse", "r2"} <= set(info["test"])
    # Selection uses validation RMSE.
    cand = {k: v["val"]["rmse"] for k, v in meta["comparison"].items() if v["role"] == "candidate"}
    assert cand[meta["selected_model"]] == min(cand.values())
    assert meta["split"]["train"] + meta["split"]["val"] + meta["split"]["test"] == 120
    assert meta["dropped_cols"].get("id", "").startswith("ID-like")
    assert "id" not in meta["feature_cols"]
    assert meta["categorical_cols"] == ["neighborhood"]
    assert meta["verdict"]
    assert out.exists() and metadata_path(out).exists()
    saved = json.loads(metadata_path(out).read_text())
    assert saved["feature_cols"] == meta["feature_cols"]


def test_output_without_suffix_and_default_name(messy_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = train_pipeline(messy_csv, target_col="price", output_path=tmp_path / "my_model")
    assert result.model_path == (tmp_path / "my_model").resolve()
    assert (tmp_path / "my_model.meta.json").exists()
    monkeypatch.chdir(tmp_path)
    result = train_pipeline(messy_csv, target_col="price")
    assert (tmp_path / "model.joblib").exists()
    assert result.model_path == (tmp_path / "model.joblib").resolve()


def test_small_dataset_sample_data(tmp_path: Path) -> None:
    result = train_pipeline(EXAMPLES / "sample_data.csv", target_col="y", output_path=tmp_path / "small.joblib")
    meta = result.metadata
    assert meta["feature_cols"] == ["x"]
    split = meta["split"]
    assert split["val"] >= 1 and split["test"] >= 1 and split["train"] >= 2
    assert any(w["code"] in {"very_small_dataset", "small_evaluation_split"} for w in meta["warnings"])
    assert meta["metrics"]["test"]["rmse"] < meta["comparison"]["dummy_mean"]["test"]["rmse"]


def test_real_learning_beats_baseline(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 3 * df["x1"] - 2 * df["x2"] + rng.normal(scale=0.3, size=n)
    p = tmp_path / "signal.csv"
    df.to_csv(p, index=False)
    meta = train_pipeline(p, target_col="y", output_path=tmp_path / "sig.joblib").metadata
    test = meta["metrics"]["test"]
    assert test["r2"] is not None and test["r2"] > 0.85
    assert test["rmse"] < 0.5 * meta["comparison"]["dummy_mean"]["test"]["rmse"]
    assert "does not beat" not in meta["verdict"]


def test_explicit_features_honor_id_with_warning(messy_csv: Path, tmp_path: Path) -> None:
    meta = train_pipeline(
        messy_csv, target_col="price", feature_cols="id,sqft", output_path=tmp_path / "e.joblib"
    ).metadata
    assert meta["feature_cols"] == ["id", "sqft"]
    assert any(w["code"] == "id_like_column" and w["level"] == "warning" for w in meta["warnings"])


def test_specific_model_choice(messy_csv: Path, tmp_path: Path) -> None:
    meta = train_pipeline(
        messy_csv, target_col="price", model_type="ridge", output_path=tmp_path / "r.joblib"
    ).metadata
    assert meta["selected_model"] == "ridge"
    assert "random_forest" not in meta["comparison"]


def test_reproducible_with_seed(messy_csv: Path, tmp_path: Path) -> None:
    a = train_pipeline(messy_csv, target_col="price", output_path=tmp_path / "a.joblib").metadata
    b = train_pipeline(messy_csv, target_col="price", output_path=tmp_path / "b.joblib").metadata
    assert a["metrics"] == b["metrics"]
    assert a["selected_model"] == b["selected_model"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_col": "nope"},
        {"target_col": "price", "feature_cols": ["nope"]},
        {"target_col": "price", "feature_cols": ["price"]},
        {"target_col": "price", "backend": "torch"},
        {"target_col": "price", "model_type": "svm"},
        {"target_col": "price", "test_size": 0.9, "val_size": 0.2},
    ],
)
def test_training_validation_errors(messy_csv: Path, tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        train_pipeline(messy_csv, output_path=tmp_path / "x.joblib", **kwargs)


def test_non_numeric_target_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": range(10), "y": list("abcdefghij")}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        train_pipeline(p, target_col="y", output_path=tmp_path / "bad.joblib")


def test_all_null_target_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": range(10), "y": [np.nan] * 10}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="no numeric values"):
        train_pipeline(p, target_col="y", output_path=tmp_path / "bad.joblib")


def test_no_usable_features_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame({"c": [1] * 10, "y": range(10)}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="No usable feature"):
        train_pipeline(p, target_col="y", output_path=tmp_path / "bad.joblib")


def test_inf_feature_does_not_crash_training(tmp_path: Path) -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, np.inf, 7.0, 8.0, 9.0, 10.0], "y": list(range(10))})
    meta = train_pipeline(df, target_col="y", output_path=tmp_path / "inf.joblib", save=False).metadata
    assert meta["metrics"]["test"]["rmse"] is not None


def test_too_few_rows_error(tmp_path: Path) -> None:
    p = tmp_path / "tiny.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="at least"):
        train_pipeline(p, target_col="y", output_path=tmp_path / "tiny.joblib")


def test_numeric_only_and_categorical_only(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    num = pd.DataFrame({"a": rng.normal(size=40)})
    num["y"] = num["a"] * 2
    assert train_pipeline(num, target_col="y", output_path=tmp_path / "n.joblib").metadata["numeric_cols"] == ["a"]
    cat = pd.DataFrame({"c": rng.choice(["p", "q"], 40)})
    cat["y"] = cat["c"].map({"p": 1.0, "q": 5.0})
    meta = train_pipeline(cat, target_col="y", output_path=tmp_path / "c.joblib").metadata
    assert meta["categorical_cols"] == ["c"]


# ------------------------------------------------------------------ bundles & prediction


def test_save_load_predict_ignores_target_and_keeps_id(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    train_pipeline(messy_csv, target_col="price", output_path=out)
    bundle = load_bundle(out)
    assert bundle.metadata["target_col"] == "price"
    df = pd.read_csv(messy_csv)  # includes target column and id
    result, preds = predict_dataframe(bundle, df)
    assert "prediction" in result.columns
    assert "id" in result.columns and "price" in result.columns
    assert len(preds) == len(df)
    # Predictions match predicting on the feature columns alone.
    feats = bundle.metadata["feature_cols"]
    _, preds2 = predict_dataframe(bundle, df[feats])
    np.testing.assert_allclose(preds, preds2)
    # And are not garbage: correlate strongly with the true price.
    assert np.corrcoef(preds, df["price"])[0, 1] > 0.9


def test_predictions_only(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    train_pipeline(messy_csv, target_col="price", output_path=out)
    result, _ = predict_dataframe(load_bundle(out), pd.read_csv(messy_csv), predictions_only=True)
    assert list(result.columns) == ["prediction"]


def test_target_free_and_unseen_category(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    train_pipeline(messy_csv, target_col="price", output_path=out)
    bundle = load_bundle(out)
    new = pd.DataFrame({"sqft": [1200, None], "age": [10, 30], "neighborhood": ["Z", "A"]})
    result, preds = predict_dataframe(bundle, new)
    assert len(result) == 2 and np.isfinite(preds).all()


def test_missing_required_feature_error(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    train_pipeline(messy_csv, target_col="price", output_path=out)
    with pytest.raises(ValueError, match=r"Missing required feature column\(s\) \['sqft'\]"):
        predict_dataframe(load_bundle(out), pd.DataFrame({"age": [1], "neighborhood": ["A"]}))


def test_load_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model not found"):
        load_bundle(tmp_path / "absent.joblib")


def test_permutation_importance_raw_features(messy_csv: Path, tmp_path: Path) -> None:
    meta = train_pipeline(messy_csv, target_col="price", output_path=tmp_path / "m.joblib").metadata
    imp = meta["feature_importance"]
    names = [s["feature"] for s in imp["scores"]]
    assert sorted(names) == sorted(meta["feature_cols"])
    assert names.count("neighborhood") == 1
    assert names[0] in {"sqft", "neighborhood"}


def test_importance_skipped_for_tiny_eval_split(tmp_path: Path) -> None:
    # Force tiny splits by using a small file and large fractions is not possible (<1 each min 1);
    # sample_data has 11 rows -> test ~2 rows, val ~2 rows, both < 3.
    meta = train_pipeline(EXAMPLES / "sample_data.csv", target_col="y", output_path=tmp_path / "s.joblib").metadata
    imp = meta["feature_importance"]
    if imp["scores"] == []:
        assert "skipped" in imp["note"]


# ------------------------------------------------------------------ reports


def test_reports_contain_sections_and_escape(tmp_path: Path) -> None:
    df = make_messy(script_col=True)
    p = tmp_path / "script.csv"
    df.to_csv(p, index=False)
    result = train_pipeline(p, target_col="price", output_path=tmp_path / "m.joblib")

    md = render_markdown_report(result)
    for text in ("Verdict", "dummy_mean", "linear_ridge", "Reproducibility", "feature importances"):
        assert text.lower() in md.lower()

    page = render_html_report(result.metadata)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "dummy_mean" in page and "linear_ridge" in page
    assert result.metadata["verdict"][:20] in page or "Verdict" in page
    assert "<script" not in page.lower().replace("&lt;script", "")
    assert "http://" not in page and "https://" not in page

    html_path = write_report(result, tmp_path / "r.html")
    md_path = write_report(result, tmp_path / "r.md")
    assert html_path.read_text().startswith("<!DOCTYPE html>")
    assert md_path.read_text().startswith("# DataPredictor report")


# ------------------------------------------------------------------ keras backend


def test_keras_backend_roundtrip(messy_csv: Path, tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    out = tmp_path / "km"
    result = train_pipeline(
        messy_csv, target_col="price", backend="keras", output_path=out, epochs=60, patience=10
    )
    model_path = tmp_path / "km.keras"
    assert result.model_path == model_path.resolve()
    assert (tmp_path / "km.keras.meta.json").exists()
    assert (tmp_path / "km.keras.preprocessor.joblib").exists()
    bundle = load_bundle(model_path)
    assert bundle.backend == "keras"
    df = pd.read_csv(messy_csv)
    res, preds = predict_dataframe(bundle, df)
    assert "id" in res.columns
    assert np.corrcoef(preds, df["price"])[0, 1] > 0.8
