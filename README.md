# DataPredictor

A modern Python toolkit for training, evaluating, and running predictions with configurable neural regression models. Built with TensorFlow/Keras, NumPy, and Pandas.

## Features

- **Train** on CSV data with configurable architecture and training options
- **Evaluate** saved models on held-out or test data
- **Predict** from the CLI (CSV or stdin) or from Python
- **2026-ready**: type hints, `pyproject.toml`, tests, Ruff, optional `uv`/`pip` install

## Requirements

- Python 3.11+

## Installation

From the project root:

```bash
# With uv (recommended)
uv sync

# Or with pip (editable)
pip install -e ".[dev]"
```

## Quick start

### 1. Train a model

```bash
datapredictor train examples/sample_data.csv -o model.keras --epochs 200
```

Options: `--feature` / `-f`, `--target` / `-t`, `--hidden` / `-H` (e.g. `64,32`), `--epochs` / `-e`, `--batch-size` / `-b`.

### 2. Evaluate

```bash
datapredictor evaluate model.keras examples/sample_data.csv
```

### 3. Predict

From a CSV (same feature columns as training):

```bash
datapredictor predict model.keras --data examples/sample_data.csv
```

Or pipe values (one per line):

```bash
echo -e "1.0\n2.0\n3.0" | datapredictor predict model.keras
```

## Project structure

```
DataPredictor/
├── pyproject.toml       # Dependencies, build, Ruff, pytest
├── src/
│   └── datapredictor/
│       ├── __init__.py
│       ├── cli.py       # Typer CLI: train, predict, evaluate
│       ├── config.py    # ModelConfig, TrainConfig
│       ├── data.py      # load_csv, prepare_xy
│       └── model.py     # build_model, train_model, load/save, evaluate
├── tests/
├── examples/
│   └── sample_data.csv
└── README.md
```

## Use as a library

```python
from datapredictor import load_csv, prepare_xy
from datapredictor.config import ModelConfig, TrainConfig
from datapredictor.model import build_model, train_model

df = load_csv("data.csv")
X, y = prepare_xy(df, feature_col="x", target_col="y")

model = build_model(X.shape[1], config=ModelConfig(hidden_units=(64, 32)))
train_model(model, X, y, config=TrainConfig(epochs=100))

model.save("my_model.keras")
```

## Interactive example (original style)

Train on sample data, then enter numbers at the prompt and see a prediction plot:

```bash
PYTHONPATH=src python examples/interactive_predict.py
```

(Requires TensorFlow and matplotlib.)

## Development

- Install dev deps: `uv sync --extra dev` or `pip install -e ".[dev]"`
- Lint/format: `ruff check src tests && ruff format src tests`
- Tests: `pytest`

## License

MIT.
