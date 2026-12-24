"""FastAPI entrypoint for the DataPredictor web UI and JSON API."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.service import (  # noqa: E402
    MAX_BYTES,
    ApiError,
    parse_csv_payload,
    predict_frame,
    profile_frame,
    sample_catalog,
    train_frame,
)
from datapredictor import __version__  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="DataPredictor", version=__version__, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": message, "detail": message}, status_code=status_code)


@app.exception_handler(ApiError)
async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return _error(str(exc), exc.status_code)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error(detail, exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return _error("Request body is invalid. Send JSON or multipart form data with a CSV payload.")


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return _error("The server could not complete that request.", 500)


async def _read_request_payload(request: Request) -> dict[str, Any]:
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) > MAX_BYTES + 64_000:
                raise ApiError(f"Request is larger than the {MAX_BYTES} byte (4 MB) CSV limit.", 413)
        except ValueError:
            pass
    content_type = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        payload: dict[str, Any] = {}
        for key in ("target", "model", "seed", "test_size", "val_size"):
            if key in form and form[key] not in (None, ""):
                payload[key] = form[key]
        if "features" in form and form["features"] not in (None, ""):
            raw_features = form["features"]
            payload["features"] = json.loads(raw_features) if str(raw_features).startswith("[") else raw_features
        upload = form.get("file") or form.get("csv")
        if hasattr(upload, "read"):
            data = await upload.read()
            if len(data) > MAX_BYTES:
                raise ApiError(f"CSV payload exceeds the {MAX_BYTES} byte (4 MB) limit.", 413)
            payload["csv"] = data.decode("utf-8-sig")
        elif isinstance(upload, str):
            payload["csv"] = upload
        score = form.get("score_file") or form.get("score_csv")
        if hasattr(score, "read"):
            data = await score.read()
            if len(data) > MAX_BYTES:
                raise ApiError(f"Scoring CSV exceeds the {MAX_BYTES} byte (4 MB) limit.", 413)
            payload["score_csv"] = data.decode("utf-8-sig")
        elif isinstance(score, str) and score.strip():
            payload["score_csv"] = score
        if "rows" in form and form["rows"] not in (None, ""):
            payload["rows"] = json.loads(str(form["rows"]))
        return payload

    body = await request.body()
    if len(body) > MAX_BYTES + 64_000:
        raise ApiError(f"Request is larger than the {MAX_BYTES} byte (4 MB) CSV limit.", 413)
    if not body:
        raise ApiError("Request body is empty.")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiError("Request body must be JSON or multipart form data.") from exc
    if not isinstance(payload, dict):
        raise ApiError("JSON body must be an object.")
    csv_text = payload.get("csv")
    if isinstance(csv_text, str) and len(csv_text.encode("utf-8")) > MAX_BYTES:
        raise ApiError(f"CSV payload exceeds the {MAX_BYTES} byte (4 MB) limit.", 413)
    score_csv = payload.get("score_csv")
    if isinstance(score_csv, str) and len(score_csv.encode("utf-8")) > MAX_BYTES:
        raise ApiError(f"Scoring CSV exceeds the {MAX_BYTES} byte (4 MB) limit.", 413)
    return payload


def _csv_from_payload(payload: dict[str, Any], key: str = "csv") -> str:
    value = payload.get(key)
    if value is None:
        raise ApiError(f"Missing '{key}' CSV payload.")
    if not isinstance(value, str):
        raise ApiError(f"'{key}' must be CSV text.")
    return value


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
        "<rect width='32' height='32' rx='8' fill='#0f6e6b'/>"
        "<text x='16' y='21' text-anchor='middle' font-size='12' fill='white'>DP</text></svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/samples")
async def samples() -> dict[str, Any]:
    return {"samples": sample_catalog()}


@app.post("/api/profile")
async def profile(request: Request) -> dict[str, Any]:
    payload = await _read_request_payload(request)
    df = parse_csv_payload(_csv_from_payload(payload))
    return profile_frame(df, target=payload.get("target"), features=payload.get("features"))


@app.post("/api/train")
async def train(request: Request) -> dict[str, Any]:
    payload = await _read_request_payload(request)
    df = parse_csv_payload(_csv_from_payload(payload))
    try:
        seed = int(payload.get("seed", 42))
        test_size = float(payload.get("test_size", 0.2))
        val_size = float(payload.get("val_size", 0.2))
    except (TypeError, ValueError) as exc:
        raise ApiError("seed, test_size, and val_size must be numeric.") from exc
    return train_frame(
        df,
        target=payload.get("target"),
        features=payload.get("features"),
        model=payload.get("model", "auto"),
        seed=seed,
        test_size=test_size,
        val_size=val_size,
    )


@app.post("/api/predict")
async def predict(request: Request) -> dict[str, Any]:
    payload = await _read_request_payload(request)
    train_df = parse_csv_payload(_csv_from_payload(payload), label="Training CSV")
    score_df = None
    if payload.get("score_csv"):
        score_df = parse_csv_payload(str(payload["score_csv"]), label="Scoring CSV")
    try:
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError) as exc:
        raise ApiError("seed must be an integer.") from exc
    return predict_frame(
        train_df,
        target=payload.get("target"),
        features=payload.get("features"),
        model=payload.get("model", "auto"),
        seed=seed,
        rows=payload.get("rows"),
        score_df=score_df,
    )
