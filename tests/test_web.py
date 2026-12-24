"""API tests for the FastAPI web app. Skipped when FastAPI is not installed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
HOUSING = (EXAMPLES / "housing_sample.csv").read_text(encoding="utf-8")
SAMPLE = (EXAMPLES / "sample_data.csv").read_text(encoding="utf-8")

client = TestClient(app)


def test_root_serves_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "DataPredictor" in response.text
    assert "never stored" in response.text.lower() or "never stored" in response.text


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"]


def test_samples() -> None:
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = {item["id"]: item for item in response.json()["samples"]}
    assert set(samples) == {"housing_sample", "sample_data"}
    assert samples["housing_sample"]["suggested_target"] == "price"
    assert "price" in samples["housing_sample"]["csv"]
    assert samples["sample_data"]["n_rows"] == 11


def test_profile_housing() -> None:
    response = client.post("/api/profile", json={"csv": HOUSING, "target": "price"})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["n_rows"] == 72
    assert data["suggested_target"] == "price"
    assert "dtype_breakdown" in data
    assert "id" in data["auto_excluded_id_cols"]


@pytest.mark.parametrize("csv_text,target", [(HOUSING, "price"), (SAMPLE, "y")])
def test_train_sample_csvs(csv_text: str, target: str) -> None:
    response = client.post("/api/train", json={"csv": csv_text, "target": target, "model": "ridge"})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["selected_model"] == "ridge"
    assert data["metrics"]["test"]["rmse"] is not None
    assert data["verdict"]
    assert data["html_report"].startswith("<!DOCTYPE html>")
    assert "schema" in data and data["schema"]["feature_cols"]
    assert "comparison" in data


def test_train_messy_csv_and_html_escaping() -> None:
    df = pd.DataFrame({
        "<script>alert(1)</script>": list(range(20)),
        "city": ["<img src=x onerror=alert(1)>"] * 10 + ["ok"] * 10,
        "y": [float(i) for i in range(20)],
    })
    csv_text = df.to_csv(index=False)
    response = client.post("/api/train", json={"csv": csv_text, "target": "y", "model": "ridge"})
    assert response.status_code == 200, response.text
    html = response.json()["html_report"]
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img src=x" not in html
    assert "&lt;img" in html


def test_predict_single_row_and_batch_preserves_id() -> None:
    train = client.post("/api/train", json={"csv": HOUSING, "target": "price", "model": "ridge"})
    assert train.status_code == 200, train.text
    schema = train.json()["schema"]
    row = {col: schema["defaults"][col] for col in schema["feature_cols"]}
    single = client.post("/api/predict", json={"csv": HOUSING, "target": "price", "model": "ridge", "rows": [row]})
    assert single.status_code == 200, single.text
    assert len(single.json()["predictions"]) == 1
    assert "prediction" in single.json()["rows"][0]

    batch = client.post(
        "/api/predict",
        json={"csv": HOUSING, "target": "price", "model": "ridge", "score_csv": HOUSING},
    )
    assert batch.status_code == 200, batch.text
    payload = batch.json()
    assert payload["n_rows"] == 72
    assert "id" in payload["columns"]
    assert "prediction" in payload["columns"]
    assert "price" in payload["columns"]
    assert payload["rows"][0]["id"] == 1001


def test_error_cases() -> None:
    empty = client.post("/api/profile", json={"csv": ""})
    assert empty.status_code == 400
    assert "error" in empty.json()
    assert "Traceback" not in empty.text

    oversized = client.post("/api/train", json={"csv": "x,y\n" + ("1,2\n" * 10), "target": "y"})
    # tiny payload is fine; oversized is checked separately
    assert oversized.status_code in {200, 400}

    huge = "x,y\n" + ("1,2\n" * 10)
    too_big = client.post(
        "/api/profile",
        content=b"{" + b"\"csv\":\"" + (b"a" * (4 * 1024 * 1024 + 10)) + b"\"}",
        headers={"Content-Type": "application/json"},
    )
    assert too_big.status_code == 413
    assert "Traceback" not in too_big.text

    bad_target = client.post("/api/train", json={"csv": HOUSING, "target": "nope"})
    assert bad_target.status_code == 400
    assert "nope" in bad_target.json()["error"]
    assert "Traceback" not in bad_target.text

    missing = client.post(
        "/api/predict",
        json={"csv": HOUSING, "target": "price", "model": "ridge", "rows": [{"bedrooms": 3}]},
    )
    assert missing.status_code == 400
    assert "sqft" in missing.json()["error"] or "Missing" in missing.json()["error"]
    del huge


def test_multipart_profile() -> None:
    response = client.post(
        "/api/profile",
        files={"file": ("housing_sample.csv", HOUSING, "text/csv")},
        data={"target": "price"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["n_rows"] == 72
