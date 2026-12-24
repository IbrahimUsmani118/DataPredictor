"""Configuration dataclasses for training and model."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model architecture and compile options."""

    hidden_units: tuple[int, ...] = (64, 32)
    activation: str = "relu"
    optimizer: str = "adam"
    loss: str = "mse"


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    epochs: int = 100
    batch_size: int = 32
    validation_split: float = 0.2
    verbose: int = 1
