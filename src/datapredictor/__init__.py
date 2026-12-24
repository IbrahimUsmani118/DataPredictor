"""DataPredictor: train, evaluate, and predict with configurable regression models."""

__version__ = "0.2.0"

from datapredictor.data import load_csv, prepare_xy

__all__ = [
    "__version__",
    "load_csv",
    "prepare_xy",
]
