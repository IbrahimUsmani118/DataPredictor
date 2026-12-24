"""DataPredictor: lightweight, local-first tabular regression for messy CSVs."""

__version__ = "0.3.0"

from datapredictor.data import load_csv, parse_feature_cols, prepare_xy
from datapredictor.pipeline import (
    ModelBundle,
    TrainResult,
    compute_regression_metrics,
    load_bundle,
    predict_dataframe,
    save_bundle,
    train_pipeline,
)
from datapredictor.quality import format_profile_text, profile_dataset

__all__ = [
    "ModelBundle",
    "TrainResult",
    "__version__",
    "compute_regression_metrics",
    "format_profile_text",
    "load_bundle",
    "load_csv",
    "parse_feature_cols",
    "predict_dataframe",
    "prepare_xy",
    "profile_dataset",
    "save_bundle",
    "train_pipeline",
]
