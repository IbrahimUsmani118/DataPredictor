# DataPredictor

A **lightweight, local-first** tabular regression CLI and Python API for small-to-medium,
messy CSVs. It handles missing values and categorical columns, compares models against
simple baselines on honest held-out splits, explains which features matter, and saves a
reusable model bundle with its metadata.

Your data never leaves your machine. The default backend uses scikit-learn only;
TensorFlow/Keras is optional.

## Features

- **Profile** a CSV: column types, missingness, duplicates, constant and ID-like columns, and target-leakage warnings
- **Train** with automatic preprocessing (median imputation + scaling for numbers, one-hot encoding for categories)
- **Honest evaluation**: seeded train/validation/test split; model selection on validation RMSE; final numbers on the held-out test split
- **Baselines**: always compares against a mean predictor and a ridge regression
- **Model selection** (`auto`): ridge, random forest, and gradient boosting; or the optional Keras backend
- **Explainability**: permutation feature importance per original column (categorical columns grouped)
- **Reports**: Markdown or self-contained HTML with a plain-English verdict
- **Reusable bundles**: the model plus a `.meta.json` file recording feature columns, target, and preprocessing, so `predict` ignores a target column in new CSVs and keeps ID columns in the output
- **Predict** from CSV or interactively from stdin

## Requirements

- Python 3.11+

## Installation

From the project root:

```bash
python -m venv .venv && source .venv/bin/activate

# Core install (scikit-learn backend, CLI, FastAPI runtime)
pip install -e .

# Local web extras (uvicorn reload + TestClient/httpx)
pip install -e ".[web]"

# Everything: optional Keras backend, plotting example, web app, and dev tools
pip install -e ".[keras,viz,web,dev]"
```

Optional extras: `keras` (TensorFlow/Keras backend), `viz` (matplotlib, used by the interactive example), `web` (uvicorn reload and httpx for local tests), `dev` (pytest, ruff), `all` (keras + viz).

## Quick start

The repository ships `examples/housing_sample.csv` (72 rows with numeric features, a categorical
`neighborhood` column, a few missing values, and an `id` column).

### 1. Profile the data

```bash
datapredictor profile examples/housing_sample.csv --target price
datapredictor profile examples/housing_sample.csv --target price --format json
```

### 2. Train a model

```bash
datapredictor train examples/housing_sample.csv --target price --output model.joblib --report report.html
```

This prints validation and held-out test metrics, a baseline comparison, feature
importances, warnings, and a plain-English verdict. It saves `model.joblib` and
`model.joblib.meta.json`.

Useful options:

| Option | Meaning |
|---|---|
| `-t, --target` | Target column (default: last column) |
| `-f, --feature` | Feature columns; repeat (`-f sqft -f bedrooms`) or comma-separate (`-f sqft,bedrooms`) |
| `--backend` | `sklearn` (default) or `keras` |
| `--model` | `auto` (default), `ridge`, `random_forest`, `gradient_boosting`, `keras` |
| `--test-size` / `--val-size` | Held-out fractions (default 0.2 / 0.2) |
| `--seed` | Random seed (default 42) |
| `--report` | Write a report; `.html` gives HTML, anything else Markdown |
| `--epochs`, `--batch-size`, `--hidden`, `--patience` | Keras backend only |

Keras backend (requires the `keras` extra):

```bash
datapredictor train examples/housing_sample.csv --target price --backend keras --output keras_model --epochs 200
```

This saves `keras_model.keras`, `keras_model.keras.meta.json`, and `keras_model.keras.preprocessor.joblib`.

### 3. Evaluate

```bash
datapredictor evaluate model.joblib --data examples/housing_sample.csv --target price
datapredictor evaluate model.joblib --data examples/housing_sample.csv --format json
```

### 4. Predict

From a CSV. The target column may be present; it is ignored, and ID columns are kept in the output:

```bash
datapredictor predict model.joblib --data examples/housing_sample.csv --output predictions.csv
datapredictor predict model.joblib --data examples/housing_sample.csv --format json
datapredictor predict model.joblib --data examples/housing_sample.csv --predictions-only
```

The small legacy example still works:

```bash
datapredictor train examples/sample_data.csv --target y --output small.joblib
datapredictor predict small.joblib --data examples/sample_data.csv
```

Interactively (prompts for each saved feature column):

```bash
datapredictor predict model.joblib
```

## Project structure

```
DataPredictor/
├── pyproject.toml
├── LICENSE
├── src/datapredictor/
│   ├── __init__.py
│   ├── cli.py        # CLI: profile, train, evaluate, predict
│   ├── config.py     # ModelConfig, TrainConfig (Keras)
│   ├── data.py       # load_csv, prepare_xy, parse_feature_cols
│   ├── quality.py    # profile_dataset, data-quality and leakage warnings
│   ├── pipeline.py   # preprocessing, splits, baselines, selection, bundles
│   ├── report.py     # Markdown / HTML reports
│   └── model.py      # optional Keras helpers (lazy TensorFlow import)
├── app/              # FastAPI web UI + JSON API
│   ├── main.py
│   ├── service.py
│   └── static/
├── tests/
├── examples/
│   ├── sample_data.csv
│   └── housing_sample.csv
└── README.md
```

## Use as a library

```python
from datapredictor import load_bundle, predict_dataframe, train_pipeline

result = train_pipeline("examples/housing_sample.csv", target_col="price", output_path="model.joblib")
print(result.metadata["metrics"]["test"])
print(result.metadata["verdict"])

bundle = load_bundle("model.joblib")
import pandas as pd

out, preds = predict_dataframe(bundle, pd.read_csv("examples/housing_sample.csv"))
print(out.head())
```

The lower-level numeric helpers `load_csv` / `prepare_xy` and the Keras helpers in
`datapredictor.model` (`build_model`, `train_model`, `save_model`, `load_model`, `evaluate_model`)
remain available. `load_model` loads with `compile=False` by default (enough for prediction and
evaluation); pass `compile=True` if you want to continue training a loaded model.

## Limitations

- Regression only (numeric target); classification is not supported yet.
- Datetime columns are not used as features automatically.
- Small datasets give noisy held-out metrics; read the warnings.
- Permutation importance is computed on held-out rows and can be unstable on tiny splits.

## Interactive example (original style)

```bash
PYTHONPATH=src python examples/interactive_predict.py
```

(Requires the `keras` and `viz` extras.)

## Web app

The repository includes a stateless FastAPI UI and JSON API. Uploaded CSVs are processed
ephemerally in memory and never stored. The server never deserializes client pickle/joblib
bytes; scoring retrains from the CSV you send.

```bash
pip install -e ".[web]"
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000. Useful endpoints: `GET /api/health`, `GET /api/samples`,
`POST /api/profile`, `POST /api/train`, `POST /api/predict`. CSV payloads are capped at 4 MB
and 20,000 rows.

### Deploy on Vercel

1. Import this repository in Vercel, or run `vercel` from the project root.
2. Keep the FastAPI preset. The entrypoint is `app/main.py` (`app.main:app`).
3. Leave the install command on the Vercel default so the Python bundle can be optimized. Dependencies come from `pyproject.toml` / `requirements.txt`, with Python from `.python-version` (3.12).
4. No TensorFlow or matplotlib packages are required at runtime.

`vercel.json` raises the function `maxDuration` to 60 seconds so training on the sample CSVs
can finish. No extra dashboard environment variables are required.

## Development

```bash
pip install -e ".[web,dev]"
ruff check .
pytest -q
```

Keras tests are skipped automatically when TensorFlow is not installed.

## License

MIT. See [LICENSE](LICENSE).
