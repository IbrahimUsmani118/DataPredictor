"""Command-line interface for training, evaluation, and prediction."""

from pathlib import Path

import numpy as np
import typer

from datapredictor.config import ModelConfig, TrainConfig
from datapredictor.data import load_csv, prepare_xy
from datapredictor.model import (
    build_model,
    evaluate_model,
    load_model,
    save_model,
    train_model,
)

app = typer.Typer(
    name="datapredictor",
    help="Train, evaluate, and run predictions with a simple regression model.",
)


@app.command()
def train(
    data_path: Path = typer.Argument(..., help="Path to CSV with features and target"),
    model_out: Path = typer.Option(
        Path("model.keras"),
        "--output",
        "-o",
        help="Path to save the trained model",
    ),
    feature_col: str | None = typer.Option(
        None, "--feature", "-f", help="Feature column(s); default: all except target"
    ),
    target_col: str | None = typer.Option(
        None, "--target", "-t", help="Target column; default: last column"
    ),
    epochs: int = typer.Option(100, "--epochs", "-e"),
    batch_size: int = typer.Option(32, "--batch-size", "-b"),
    hidden: str = typer.Option(
        "64,32", "--hidden", "-H", help="Comma-separated hidden layer sizes"
    ),
) -> None:
    """Train a model on a CSV dataset and save it."""
    df = load_csv(data_path, feature_col=feature_col, target_col=target_col)
    X, y = prepare_xy(df, feature_col=feature_col, target_col=target_col)

    model_cfg = ModelConfig(hidden_units=tuple(int(x) for x in hidden.split(",")))
    train_cfg = TrainConfig(epochs=epochs, batch_size=batch_size)

    model = build_model(X.shape[1], config=model_cfg)
    train_model(model, X, y, config=train_cfg)

    out = save_model(model, model_out)
    typer.echo(f"Model saved to {out}")

    metrics = evaluate_model(model, X, y)
    typer.echo(f"Final metrics: {metrics}")


@app.command()
def predict(
    model_path: Path = typer.Argument(..., help="Path to saved model (.keras)"),
    data_path: Path | None = typer.Option(
        None, "--data", "-d", help="CSV with feature columns; if omitted, read from stdin"
    ),
    feature_col: str | None = typer.Option(None, "--feature", "-f"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write predictions to CSV; default: stdout"
    ),
) -> None:
    """Run predictions with a saved model."""
    model = load_model(model_path)

    if data_path is not None:
        df = load_csv(data_path, feature_col=feature_col)
        if feature_col is not None:
            cols = [feature_col] if isinstance(feature_col, str) else list(feature_col)
            X = df[cols].values.astype(np.float32)
        else:
            X = df.values.astype(np.float32)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
    else:
        typer.echo("Enter one number per line (empty line to finish):", err=True)
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if not line.strip():
                break
            lines.append(line)
        X = np.array([[float(x)] for x in lines], dtype=np.float32)
        if X.size == 0:
            typer.echo("No input values.", err=True)
            raise typer.Exit(1)

    preds = model.predict(X, verbose=0)
    preds_flat = preds.flatten()

    if output is not None:
        import pandas as pd

        pd.DataFrame({"prediction": preds_flat}).to_csv(output, index=False)
        typer.echo(f"Predictions written to {output}")
    else:
        for p in preds_flat:
            typer.echo(p)


@app.command()
def evaluate(
    model_path: Path = typer.Argument(..., help="Path to saved model"),
    data_path: Path = typer.Argument(..., help="Path to CSV with features and target"),
    feature_col: str | None = typer.Option(None, "--feature", "-f"),
    target_col: str | None = typer.Option(None, "--target", "-t"),
) -> None:
    """Evaluate a saved model on a dataset."""
    model = load_model(model_path)
    df = load_csv(data_path, feature_col=feature_col, target_col=target_col)
    X, y = prepare_xy(df, feature_col=feature_col, target_col=target_col)
    metrics = evaluate_model(model, X, y)
    typer.echo("Metrics:")
    for k, v in metrics.items():
        typer.echo(f"  {k}: {v}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
