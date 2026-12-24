"""
Interactive prediction with plotting (similar to the original DataPredictor script).
Train on example data, then enter values at the prompt and see predictions + plot.

Run from project root with: python -m examples.interactive_predict
Or: PYTHONPATH=src python examples/interactive_predict.py
"""

import sys
from pathlib import Path

# Allow running from repo root without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib.pyplot as plt
import numpy as np

from datapredictor import load_csv, prepare_xy
from datapredictor.config import ModelConfig, TrainConfig
from datapredictor.model import build_model, train_model

DATA_PATH = Path(__file__).parent / "sample_data.csv"


def main() -> None:
    print("Loading data and training model...")
    df = load_csv(DATA_PATH)
    X, y = prepare_xy(df, feature_col="x", target_col="y")
    model = build_model(1, config=ModelConfig(hidden_units=(10,)))
    train_model(model, X, y, config=TrainConfig(epochs=100, verbose=0))

    num_values = int(input("Enter the number of values you want to calculate: "))
    input_values = []
    for i in range(num_values):
        val = float(input(f"Enter value {i + 1}: "))
        input_values.append([val])

    input_arr = np.array(input_values, dtype=np.float32)
    predictions = model.predict(input_arr, verbose=0)

    print("Predictions:", predictions.flatten().tolist())

    x_flat = input_arr.flatten()
    y_pred = predictions.flatten()
    plt.scatter(x_flat, y_pred, color="blue", label="Prediction")
    plt.scatter(x_flat, x_flat, color="red", label="User Input")
    plt.xlabel("Input Values")
    plt.ylabel("Predictions")
    plt.title("Predictions vs Input Values")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
