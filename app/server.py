"""FastAPI server for the City Hotel (H2) 3D ML web application.

Run from the repository root:
    uvicorn app.server:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import BatchPredictionResponse, BookingInput, SinglePredictionResponse, TaskName
from app.services import (
    OUTPUTS_DIR,
    ROOT,
    get_dataset_overview,
    get_task_summary,
    predict_csv,
    predict_single,
    reload_artifact,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORTS_DIR = ROOT / "reports"

app = FastAPI(title="City Hotel (H2) — 3D ML Reception", version="0.2.0")

if OUTPUTS_DIR.is_dir():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
if REPORTS_DIR.is_dir():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/dataset")
def dataset_overview():
    return get_dataset_overview()


@app.get("/api/task/{task}")
def task_summary(task: TaskName):
    return get_task_summary(task)


@app.post("/api/artifacts/{task}/reload")
def artifact_reload(task: TaskName):
    return reload_artifact(task)


@app.post("/api/predict/{task}", response_model=SinglePredictionResponse)
def predict_one(task: TaskName, booking: BookingInput):
    try:
        return predict_single(task, booking)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/api/predict/{task}/csv", response_model=BatchPredictionResponse)
async def predict_batch(task: TaskName, file: UploadFile = File(...), model: str = "all"):
    raw = await file.read()
    try:
        return predict_csv(task, raw, model=model)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
