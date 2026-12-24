"""Command-line interface: profile, train, evaluate, and predict."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import typer

from datapredictor.data import load_csv, parse_feature_cols, read_csv_file
from datapredictor.pipeline import (
    ModelBundle,
    compute_regression_metrics,
    load_bundle,
    predict_dataframe,
    train_pipeline,
)
from datapredictor.quality import format_profile_text, profile_dataset

app = typer.Typer(
    name="datapredictor",
    help="Lightweight, local-first tabular regression: profile, train, evaluate, and predict on CSVs.",
    no_args_is_help=True,
)

FEATURE_HELP = "Feature column(s); repeat flag or pass comma-separated names."


def parse_hidden_units(value: str) -> tuple[int, ...]:
    """Parse "64,32" into (64, 32); raise ValueError on invalid input."""
    parts = [p.strip() for p in value.split(",")]
    if not value.strip() or any(not p for p in parts):
        raise ValueError(f"Invalid --hidden value {value!r}: use comma-separated positive integers, e.g. 64,32.")
    units = []
    for p in parts:
        try:
            u = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid --hidden value {value!r}: {p!r} is not an integer.") from exc
        if u <= 0:
            raise ValueError(f"Invalid --hidden value {value!r}: layer sizes must be positive.")
        units.append(u)
    return tuple(units)


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"Error: {exc}", err=True)
    return typer.Exit(code=1)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _metrics_line(label: str, m: dict[str, Any]) -> str:
    return f"  {label:<12} MAE={_fmt(m.get('mae'))}  RMSE={_fmt(m.get('rmse'))}  R^2={_fmt(m.get('r2'))}"


def _print_warnings(warns: list[dict[str, Any]]) -> None:
    if not warns:
        return
    typer.echo("Warnings:")
    for w in warns:
        typer.echo(f"  [{w['level']}] {w['message']}")
    typer.echo("")


def _print_training_summary(meta: dict[str, Any], model_path: Path | None) -> None:
    split = meta["split"]
    typer.echo(
        f"Trained on {split['n_rows_used']} rows "
        f"(train={split['train']}, validation={split['val']}, test={split['test']}), seed={meta['seed']}."
    )
    typer.echo(f"Target: {meta['target_col']}   Features: {', '.join(meta['feature_cols'])}")
    if meta.get("dropped_cols"):
        typer.echo("Dropped columns: " + ", ".join(f"{c} ({r})" for c, r in meta["dropped_cols"].items()))
    typer.echo(f"Selected model: {meta['selected_model']} (backend: {meta['backend']})")
    typer.echo("")
    typer.echo("Held-out metrics for the selected model:")
    typer.echo(_metrics_line("Validation", meta["metrics"]["val"]))
    typer.echo(_metrics_line("Test", meta["metrics"]["test"]))
    typer.echo("")
    typer.echo("Model & baseline comparison (validation / test RMSE):")
    typer.echo(f"  {'model':<20} {'role':<10} {'val RMSE':>10} {'test RMSE':>10} {'test MAE':>10} {'test R^2':>9}")
    for name, info in meta["comparison"].items():
        mark = " *" if name == meta["selected_model"] else ""
        typer.echo(
            f"  {name + mark:<20} {info['role']:<10} {_fmt(info['val']['rmse']):>10} "
            f"{_fmt(info['test']['rmse']):>10} {_fmt(info['test']['mae']):>10} {_fmt(info['test']['r2']):>9}"
        )
    typer.echo("  (* = selected by validation RMSE)")
    typer.echo("")
    imp = meta.get("feature_importance") or {}
    if imp.get("scores"):
        typer.echo(f"Top feature importances (permutation, {imp.get('split')} split):")
        for s in imp["scores"][:10]:
            typer.echo(f"  {s['feature']:<24} {s['importance']:.4f} +/- {s['std']:.4f}")
    else:
        typer.echo(f"Feature importance: {imp.get('note', 'not available')}")
    typer.echo("")
    _print_warnings(meta.get("warnings", []))
    typer.echo(f"Verdict: {meta['verdict']}")
    if model_path is not None:
        typer.echo(f"Model saved to {model_path}")


@app.command()
def profile(
    data: Path = typer.Argument(..., help="Path to CSV file"),
    target: str | None = typer.Option(None, "--target", "-t", help="Target column (enables leakage checks)"),
    format: str = typer.Option("text", "--format", help="Output format: text or json"),
) -> None:
    """Summarize a CSV and flag data-quality and leakage issues."""
    try:
        if format not in {"text", "json"}:
            raise ValueError(f"Unknown --format '{format}'. Use text or json.")
        df = read_csv_file(data)
        result = profile_dataset(df, target_col=target)
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        raise _fail(exc) from exc
    if format == "json":
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(format_profile_text(result))


@app.command()
def train(
    data: Path = typer.Argument(..., help="Path to CSV with features and target"),
    target: str | None = typer.Option(None, "--target", "-t", help="Target column; default: last column"),
    feature: list[str] | None = typer.Option(None, "-f", "--feature", help=FEATURE_HELP),
    backend: str = typer.Option("sklearn", "--backend", help="sklearn (default) or keras"),
    model: str = typer.Option("auto", "--model", help="auto, ridge, random_forest, gradient_boosting, or keras"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Where to save the model"),
    test_size: float = typer.Option(0.2, "--test-size", help="Fraction of rows held out for testing"),
    val_size: float = typer.Option(0.2, "--val-size", help="Fraction of rows held out for validation"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Keras only: training epochs"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Keras only: batch size"),
    hidden: str = typer.Option("64,32", "--hidden", "-H", help="Keras only: comma-separated hidden layer sizes"),
    patience: int = typer.Option(15, "--patience", help="Keras only: early-stopping patience (0 disables)"),
    report: Path | None = typer.Option(None, "--report", help="Write a report (.html for HTML, otherwise Markdown)"),
) -> None:
    """Train a regression model with honest validation/test evaluation and baselines."""
    try:
        hidden_units = parse_hidden_units(hidden)
        feature_cols = parse_feature_cols(feature)
        result = train_pipeline(
            data,
            target_col=target,
            feature_cols=feature_cols,
            backend=backend,
            model_type=model,
            output_path=output,
            test_size=test_size,
            val_size=val_size,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            hidden_units=hidden_units,
            patience=patience if patience > 0 else None,
        )
        if report is not None:
            from datapredictor.report import write_report

            write_report(result, report)
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        raise _fail(exc) from exc
    _print_training_summary(result.metadata, result.model_path)
    if report is not None:
        typer.echo(f"Report written to {report}")


def _load(model_path: Path) -> ModelBundle:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = load_bundle(model_path)
    for w in caught:
        typer.echo(f"Warning: {w.message}", err=True)
    return bundle


def _resolve_eval_features(bundle: ModelBundle, feature: list[str] | None) -> list[str] | None:
    return parse_feature_cols(feature)


@app.command()
def evaluate(
    model_path: Path = typer.Argument(..., help="Path to saved model"),
    data: Path | None = typer.Argument(None, help="(Deprecated) CSV path; prefer --data"),
    data_opt: Path | None = typer.Option(None, "--data", "-d", help="CSV with features and target"),
    target: str | None = typer.Option(None, "--target", "-t", help="Target column; default: saved target"),
    feature: list[str] | None = typer.Option(None, "-f", "--feature", help=FEATURE_HELP),
    format: str = typer.Option("text", "--format", help="Output format: text or json"),
) -> None:
    """Evaluate a saved model on a dataset."""
    try:
        if format not in {"text", "json"}:
            raise ValueError(f"Unknown --format '{format}'. Use text or json.")
        data_path = data_opt or data
        if data_path is None:
            raise ValueError("No data file given. Use --data <file.csv>.")
        bundle = _load(model_path)
        target_col = target or bundle.metadata.get("target_col")
        df = load_csv(data_path, target_col=target_col)
        if target_col is None:
            target_col = str(df.columns[-1])
        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found in {data_path}. Available columns: {list(df.columns)}"
            )
        import pandas as pd

        y = pd.to_numeric(df[target_col], errors="coerce")
        if (y.isna() & df[target_col].notna()).any():
            raise ValueError(f"Target column '{target_col}' contains non-numeric values.")
        mask = y.notna()
        if not bool(mask.any()):
            raise ValueError(f"Target column '{target_col}' has no numeric values.")
        feats = _resolve_eval_features(bundle, feature)
        _, preds = predict_dataframe(bundle, df.loc[mask], feature_cols=feats)
        metrics = compute_regression_metrics(y.loc[mask].to_numpy(dtype=float), preds)
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        raise _fail(exc) from exc

    payload = {"model": str(model_path), "data": str(data_path), "target": target_col,
               "rows": int(mask.sum()), **metrics}
    if format == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"Evaluation on {data_path} ({int(mask.sum())} rows, target '{target_col}'). "
            "These metrics use every scored row, including rows that may have been in training."
        )
        typer.echo(f"  MAE={_fmt(metrics['mae'])}  RMSE={_fmt(metrics['rmse'])}  R^2={_fmt(metrics['r2'])}")


def _interactive_inputs(bundle: ModelBundle) -> Any:
    import pandas as pd

    features = bundle.metadata.get("feature_cols")
    categorical = set(bundle.metadata.get("categorical_cols") or [])
    interactive = sys.stdin.isatty()
    rows: list[dict[str, Any]] = []
    if features:
        if interactive:
            typer.echo("Enter one value per feature (empty line to finish):", err=True)
        while True:
            row: dict[str, Any] = {}
            stop = False
            for col in features:
                if interactive:
                    typer.echo(f"{col}: ", err=True, nl=False)
                try:
                    line = input()
                except EOFError:
                    stop = True
                    break
                if not line.strip() and not row:
                    stop = True
                    break
                value = line.strip()
                if col in categorical:
                    row[col] = value if value else None
                else:
                    try:
                        row[col] = float(value) if value else None
                    except ValueError as exc:
                        raise ValueError(f"Invalid number {value!r} for feature '{col}'.") from exc
            if stop:
                break
            rows.append(row)
        if not rows:
            raise ValueError("No input values.")
        return pd.DataFrame(rows, columns=list(features))

    # Legacy model without metadata: one number per line (single feature).
    if interactive:
        typer.echo("Enter one number per line (empty line to finish):", err=True)
    values = []
    for line in sys.stdin:
        if not line.strip():
            break
        try:
            values.append(float(line))
        except ValueError as exc:
            raise ValueError(f"Invalid number {line.strip()!r}.") from exc
    if not values:
        raise ValueError("No input values.")
    return pd.DataFrame({"feature": values})


@app.command()
def predict(
    model_path: Path = typer.Argument(..., help="Path to saved model"),
    data: Path | None = typer.Option(None, "--data", "-d", help="CSV with feature columns; if omitted, read from stdin"),
    feature: list[str] | None = typer.Option(None, "-f", "--feature", help=FEATURE_HELP),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write predictions to a file; default: stdout"),
    format: str = typer.Option("csv", "--format", help="Output format: csv or json"),
    predictions_only: bool = typer.Option(False, "--predictions-only", help="Output only the prediction column"),
) -> None:
    """Run predictions with a saved model."""
    try:
        if format not in {"csv", "json"}:
            raise ValueError(f"Unknown --format '{format}'. Use csv or json.")
        bundle = _load(model_path)
        feats = parse_feature_cols(feature)
        df = read_csv_file(data) if data is not None else _interactive_inputs(bundle)
        if data is None and not bundle.metadata.get("feature_cols") and bundle.backend == "sklearn":
            # Legacy sklearn model: assume the single entered column is the only feature.
            feats = feats or ["feature"]
        out_df, preds = predict_dataframe(bundle, df, feature_cols=feats, predictions_only=predictions_only)
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        raise _fail(exc) from exc

    if format == "json":
        text = out_df.to_json(orient="records", indent=2)
    else:
        text = out_df.to_csv(index=False).rstrip("\n")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"Predictions written to {output}")
    else:
        typer.echo(text)
    del preds


def main() -> None:
    app()


if __name__ == "__main__":
    main()
