"""Tests for the optional Keras model helpers."""

import warnings
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from datapredictor.config import ModelConfig, TrainConfig  # noqa: E402
from datapredictor.model import (  # noqa: E402
    build_model,
    evaluate_model,
    load_model,
    save_model,
    train_model,
    validate_hidden_units,
)


def test_build_model() -> None:
    model = build_model(3, config=ModelConfig(hidden_units=(4, 2)))
    assert isinstance(model, tf.keras.Model)
    out = model(np.random.randn(2, 3).astype(np.float32))
    assert out.shape == (2, 1)


def test_build_model_no_input_shape_deprecation() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_model(3, config=ModelConfig(hidden_units=(4,)))
    bad = [w for w in caught if "input_shape" in str(w.message) or "input_dim" in str(w.message)]
    assert not bad


def test_train_and_evaluate() -> None:
    # Simple linear relation: y = 2*x
    X = np.linspace(0, 1, 100).astype(np.float32).reshape(-1, 1)
    y = (2 * X).flatten()
    model = build_model(1, config=ModelConfig(hidden_units=(8, 4)))
    train_model(model, X, y, config=TrainConfig(epochs=5, verbose=0))
    metrics = evaluate_model(model, X, y)
    assert "loss" in metrics
    assert metrics["loss"] >= 0


def test_training_reduces_loss() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 1)).astype(np.float32)
    y = (2 * X[:, 0] + 1).astype(np.float32)
    tf.keras.utils.set_random_seed(0)
    model = build_model(1, config=ModelConfig(hidden_units=(16, 8)))
    before = evaluate_model(model, X, y)["loss"]
    train_model(model, X, y, config=TrainConfig(epochs=200, verbose=0), seed=0)
    after = evaluate_model(model, X, y)["loss"]
    assert after < before * 0.1


def test_train_with_validation_data_and_early_stopping() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(150, 2)).astype(np.float32)
    y = (X[:, 0] - X[:, 1]).astype(np.float32)
    model = build_model(2, config=ModelConfig(hidden_units=(8,)))
    history = train_model(
        model, X[:100], y[:100], config=TrainConfig(epochs=30, verbose=0),
        validation_data=(X[100:], y[100:]), seed=1, early_stopping_patience=5,
    )
    assert "val_loss" in history.history


def test_save_and_load(tmp_path: Path) -> None:
    model = build_model(2, config=ModelConfig(hidden_units=(4,)))
    X = np.random.randn(10, 2).astype(np.float32)
    model.predict(X, verbose=0)
    path = tmp_path / "m.keras"
    save_model(model, path)
    assert path.exists()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_model(path)
    assert not [w for w in caught if "optimizer" in str(w.message)]
    np.testing.assert_allclose(
        loaded.predict(X, verbose=0),
        model.predict(X, verbose=0),
        atol=1e-5,
    )


def test_evaluate_metrics_keys_and_values(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(120, 1)).astype(np.float32)
    y = (2 * X[:, 0] + 1).astype(np.float32)
    model = build_model(1, config=ModelConfig(hidden_units=(16,)))
    train_model(model, X, y, config=TrainConfig(epochs=150, verbose=0), seed=2)
    path = save_model(model, tmp_path / "m.keras")
    loaded = load_model(path)
    m1 = evaluate_model(model, X, y)
    m2 = evaluate_model(loaded, X, y)
    assert set(m2) == {"loss", "mae", "rmse", "r2"}
    for k in m1:
        assert m1[k] == pytest.approx(m2[k])
    preds = loaded.predict(X, verbose=0).reshape(-1)
    assert m2["mae"] == pytest.approx(float(np.mean(np.abs(y - preds))), rel=1e-4)
    assert m2["rmse"] == pytest.approx(float(np.sqrt(np.mean((y - preds) ** 2))), rel=1e-4)
    assert m2["loss"] == pytest.approx(m2["rmse"] ** 2, rel=1e-4)
    assert m2["r2"] is not None and m2["r2"] > 0.9


def test_load_model_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model not found"):
        load_model(tmp_path / "nope.keras")


@pytest.mark.parametrize("hidden", [(), (0,), (-3, 4), (2.5,), (True,)])
def test_invalid_hidden_units(hidden: tuple) -> None:
    with pytest.raises(ValueError, match="hidden_units"):
        build_model(2, config=ModelConfig(hidden_units=hidden))
    with pytest.raises(ValueError):
        validate_hidden_units(hidden)


def test_legacy_keras_bundle_fallback(tmp_path: Path) -> None:
    import pandas as pd

    from datapredictor.pipeline import load_bundle, predict_dataframe

    model = build_model(1, config=ModelConfig(hidden_units=(4,)))
    path = save_model(model, tmp_path / "legacy.keras")
    with pytest.warns(UserWarning, match="legacy"):
        bundle = load_bundle(path)
    assert bundle.legacy
    out, preds = predict_dataframe(bundle, pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 4.0]}), feature_cols="x")
    assert len(preds) == 2 and "prediction" in out.columns
