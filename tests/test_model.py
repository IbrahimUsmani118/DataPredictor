"""Tests for model build, train, and evaluate."""

import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from datapredictor.config import ModelConfig, TrainConfig
from datapredictor.model import (
    build_model,
    evaluate_model,
    load_model,
    save_model,
    train_model,
)


def test_build_model() -> None:
    model = build_model(3, config=ModelConfig(hidden_units=(4, 2)))
    assert isinstance(model, tf.keras.Model)
    out = model(np.random.randn(2, 3).astype(np.float32))
    assert out.shape == (2, 1)


def test_train_and_evaluate() -> None:
    # Simple linear relation: y = 2*x
    X = np.linspace(0, 1, 100).astype(np.float32).reshape(-1, 1)
    y = (2 * X).flatten()
    model = build_model(1, config=ModelConfig(hidden_units=(8, 4)))
    train_model(model, X, y, config=TrainConfig(epochs=5, verbose=0))
    metrics = evaluate_model(model, X, y)
    assert "loss" in metrics
    assert metrics["loss"] >= 0


def test_save_and_load() -> None:
    model = build_model(2, config=ModelConfig(hidden_units=(4,)))
    X = np.random.randn(10, 2).astype(np.float32)
    model.predict(X, verbose=0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.keras"
        save_model(model, path)
        assert path.exists()
        loaded = load_model(path)
        np.testing.assert_allclose(
            loaded.predict(X, verbose=0),
            model.predict(X, verbose=0),
            atol=1e-5,
        )
