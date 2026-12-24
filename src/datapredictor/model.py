"""Optional Keras/TensorFlow regression model helpers.

TensorFlow is imported lazily inside functions so that "import datapredictor" and the
default scikit-learn backend work without TensorFlow installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from datapredictor.config import ModelConfig, TrainConfig

if TYPE_CHECKING:  # pragma: no cover
    import tensorflow as tf

KERAS_INSTALL_HINT = "Install it with: pip install 'datapredictor[keras]'"


def _import_keras() -> Any:
    try:
        import keras
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"The Keras backend requires TensorFlow/Keras, which is not installed. {KERAS_INSTALL_HINT}"
        ) from exc
    return keras


def validate_hidden_units(hidden_units: Sequence[int]) -> tuple[int, ...]:
    """Validate hidden layer sizes: a non-empty sequence of positive integers."""
    units = tuple(hidden_units)
    if not units:
        raise ValueError("hidden_units must contain at least one layer size, e.g. (64, 32).")
    for u in units:
        if isinstance(u, bool) or not isinstance(u, (int, np.integer)) or u <= 0:
            raise ValueError(f"hidden_units must be positive integers, got {u!r} in {list(units)}.")
    return tuple(int(u) for u in units)


def build_model(
    input_dim: int,
    config: ModelConfig | None = None,
) -> tf.keras.Model:
    """Build a feedforward regression model.

    Args:
        input_dim: Number of input features.
        config: Model config; uses defaults if None.

    Returns:
        Compiled Keras model.
    """
    keras = _import_keras()
    cfg = config or ModelConfig()
    if input_dim <= 0:
        raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")
    hidden = validate_hidden_units(cfg.hidden_units)

    layers: list[Any] = [keras.Input(shape=(input_dim,))]
    layers.extend(keras.layers.Dense(units, activation=cfg.activation) for units in hidden)
    layers.append(keras.layers.Dense(1))

    model = keras.Sequential(layers)
    model.compile(optimizer=cfg.optimizer, loss=cfg.loss, metrics=["mae"])
    return model


def train_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    config: TrainConfig | None = None,
    validation_data: tuple[np.ndarray, np.ndarray] | None = None,
    callbacks: Sequence[Any] | None = None,
    seed: int | None = None,
    early_stopping_patience: int | None = None,
) -> tf.keras.callbacks.History:
    """Train the model on (X, y).

    Args:
        model: Compiled Keras model.
        X: Feature matrix, shape (n_samples, n_features).
        y: Target vector, shape (n_samples,).
        config: Training config; uses defaults if None.
        validation_data: Optional (X_val, y_val). When given, config.validation_split is ignored.
        callbacks: Optional extra Keras callbacks.
        seed: Optional random seed applied before fitting.
        early_stopping_patience: If set and validation data is available, stop early when
            val_loss has not improved for this many epochs and restore the best weights.

    Returns:
        Training history.
    """
    keras = _import_keras()
    cfg = config or TrainConfig()
    if seed is not None:
        keras.utils.set_random_seed(seed)

    cb = list(callbacks or [])
    fit_kwargs: dict[str, Any] = {}
    if validation_data is not None:
        fit_kwargs["validation_data"] = validation_data
        has_validation = True
    else:
        fit_kwargs["validation_split"] = cfg.validation_split
        has_validation = cfg.validation_split > 0
    if early_stopping_patience is not None and has_validation:
        if early_stopping_patience <= 0:
            raise ValueError(f"early_stopping_patience must be positive, got {early_stopping_patience}.")
        cb.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=early_stopping_patience, restore_best_weights=True
            )
        )

    return model.fit(
        X,
        y,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        verbose=cfg.verbose,
        callbacks=cb or None,
        **fit_kwargs,
    )


def load_model(path: str | Path, compile: bool = False) -> tf.keras.Model:
    """Load a saved Keras model.

    Loaded with compile=False by default, which avoids optimizer-state warnings and is
    enough for prediction and evaluation (metrics are computed from predictions).
    Pass compile=True if you intend to continue training the loaded model.

    Args:
        path: Path to .keras file or SavedModel directory.
        compile: Whether to restore the compiled optimizer/loss state.

    Returns:
        Loaded Keras model.
    """
    keras = _import_keras()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return keras.models.load_model(path, compile=compile)


def save_model(model: tf.keras.Model, path: str | Path) -> Path:
    """Save the model to path.

    Args:
        model: Keras model to save.
        path: Output path (.keras or directory for SavedModel).

    Returns:
        Resolved path where model was saved.
    """
    _import_keras()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path.resolve()


def predict_array(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """Predict and return a flat float64 array."""
    return np.asarray(model.predict(np.asarray(X, dtype=np.float32), verbose=0)).reshape(-1).astype(float)


def evaluate_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, float | None]:
    """Compute loss (MSE), MAE, RMSE, and R^2 on (X, y) from model predictions.

    Metrics are computed directly from predictions, so results do not depend on the
    model's compiled metric order and work for models loaded with compile=False.

    Returns:
        Dict with keys 'loss', 'mae', 'rmse', 'r2' (r2 is None with < 2 samples or
        zero target variance).
    """
    _import_keras()
    from datapredictor.pipeline import compute_regression_metrics

    y_true = np.asarray(y, dtype=float).reshape(-1)
    y_pred = predict_array(model, X)
    metrics = compute_regression_metrics(y_true, y_pred)
    loss = float(np.mean((y_true - y_pred) ** 2)) if len(y_true) else float("nan")
    return {"loss": loss, "mae": metrics["mae"], "rmse": metrics["rmse"], "r2": metrics["r2"]}
