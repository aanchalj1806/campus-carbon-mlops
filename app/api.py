"""
api.py - FastAPI service that serves the champion model.

Endpoints:
  GET  /health        -> service status and the model version in use
  POST /predict       -> predicted co2_kg for one day of inputs
  POST /reload-model  -> load the latest "champion" from the MLflow registry (call after retraining)

Run:  uvicorn app.api:app --reload --port 8000
Docs: http://localhost:8000/docs  (interactive Swagger UI)
"""

import sys
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.train import CHAMPION_ALIAS, MODEL_NAME, build_features, load_champion  # noqa: E402

# Holds the loaded model so every request reuses it
state = {"model": None, "version": None, "model_type": None, "error": None}


def load_model_into_state():
    """Load the champion model without replacing a working model on failure."""
    try:
        model, version, model_type = load_champion()
    except Exception as exc:  # e.g. no model registered yet
        state["error"] = (
            f"Could not load '{MODEL_NAME}@{CHAMPION_ALIAS}': {exc}. "
            "Run: python src/train.py"
        )
        return False
    state.update(model=model, version=version, model_type=model_type, error=None)
    return True


@asynccontextmanager
async def lifespan(app):
    """Load the model once when the server starts."""
    load_model_into_state()
    yield


app = FastAPI(title="Campus Carbon API", version="1.0", lifespan=lifespan,
              description="Predicts daily campus CO2 emissions (kg) with the champion model.")


class DayInput(BaseModel):
    """One day of campus data. Ranges reject impossible or clearly wrong values."""
    date: Date = Field(..., description="Day to predict (used for day of week and month)", examples=["2025-04-15"])
    electricity_kwh: float = Field(..., ge=0, le=20000, examples=[6500])
    diesel_litres: float = Field(..., ge=0, le=200, examples=[25])
    num_ac_units: int = Field(..., ge=0, le=500, examples=[60])
    bus_trips: int = Field(..., ge=0, le=200, examples=[50])
    occupancy: int = Field(..., ge=0, le=10000, examples=[2600])
    is_holiday: int = Field(..., ge=0, le=1, examples=[0])
    is_exam_week: int = Field(..., ge=0, le=1, examples=[0])
    temperature_c: float = Field(..., ge=-10, le=50, examples=[36])


class Prediction(BaseModel):
    co2_kg: float
    model_version: int
    model_type: str


@app.get("/health")
def health():
    """Service status and the model version in use."""
    if state["model"] is None:
        return {"status": "no_model", "model_version": None, "detail": state["error"]}
    return {"status": "ok", "model_version": state["version"], "model_type": state["model_type"]}


@app.post("/predict", response_model=Prediction)
def predict(day: DayInput):
    """Predict CO2 (kg) for one day."""
    if state["model"] is None:
        raise HTTPException(status_code=503, detail=state["error"] or "Model not loaded")
    try:
        X, _ = build_features(pd.DataFrame([day.model_dump()]))
        co2 = float(state["model"].predict(X)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    return Prediction(co2_kg=round(max(co2, 0.0), 1), model_version=state["version"],
                      model_type=state["model_type"])


@app.post("/reload-model")
def reload_model():
    """Reload the champion from the registry (use after retraining promotes a new version)."""
    old = state["version"]
    if not load_model_into_state():
        raise HTTPException(status_code=503, detail=state["error"])
    return {"status": "reloaded", "previous_version": old, "model_version": state["version"],
            "model_type": state["model_type"]}
