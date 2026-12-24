"""Model build, train, and save/load."""

from pathlib import Path

import numpy as np
import tensorflow as tf

from datapredictor.config import ModelConfig, TrainConfig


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
    cfg = config or ModelConfig()
    layers: list[tf.keras.layers.Layer] = []
    for i, units in enumerate(cfg.hidden_units):
        layers.append(
            tf.keras.layers.Dense(
                units,
                activation=cfg.activation,
                input_shape=(input_dim,) if i == 0 else None,
            )
        )
    layers.append(tf.keras.layers.Dense(1))

    model = tf.keras.Sequential(layers)
    model.compile(optimizer=cfg.optimizer, loss=cfg.loss, metrics=["mae"])
    return model


def train_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    config: TrainConfig | None = None,
) -> tf.keras.callbacks.History:
    """Train the model on (X, y).

    Args:
        model: Compiled Keras model.
        X: Feature matrix, shape (n_samples, n_features).
        y: Target vector, shape (n_samples,).
        config: Training config; uses defaults if None.

    Returns:
        Training history.
    """
    cfg = config or TrainConfig()
    return model.fit(
        X,
        y,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        validation_split=cfg.validation_split,
        verbose=cfg.verbose,
    )


def load_model(path: str | Path) -> tf.keras.Model:
    """Load a saved Keras model.

    Args:
        path: Path to .keras file or SavedModel directory.

    Returns:
        Loaded Keras model.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return tf.keras.models.load_model(path)


def save_model(model: tf.keras.Model, path: str | Path) -> Path:
    """Save the model to path.

    Args:
        model: Keras model to save.
        path: Output path (.keras or directory for SavedModel).

    Returns:
        Resolved path where model was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path.resolve()


def evaluate_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Compute loss and MAE on (X, y).

    Args:
        model: Compiled Keras model.
        X: Feature matrix.
        y: Target vector.

    Returns:
        Dict with keys 'loss' and 'mae' (and any other model metrics).
    """
    result = model.evaluate(X, y, verbose=0)
    if isinstance(result, (list, tuple)):
        names = model.metrics_names
        return dict(zip(names, (float(x) for x in result), strict=True))
    return {"loss": float(result)}
