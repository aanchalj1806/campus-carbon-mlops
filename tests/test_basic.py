"""
Basic tests for campus-carbon-mlops. Run: pytest -v

1. The data generator returns the expected columns, no nulls, and positive CO2
2. A trained model predicts a positive number
3. The API /health endpoint returns 200
4. A failed champion reload keeps the current model available
"""

import sys
import threading
import time
from pathlib import Path

import requests
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.generate_data import COLUMNS, generate_campus_data  # noqa: E402
from src.train import build_features, get_models, time_split  # noqa: E402


def test_generator_columns_no_nulls_positive_co2():
    df = generate_campus_data(start_date="2023-01-01", days=120)
    assert list(df.columns) == COLUMNS
    assert len(df) == 120
    assert df.isnull().sum().sum() == 0
    assert (df["co2_kg"] > 0).all()


def test_trained_model_predicts_positive():
    df = generate_campus_data(start_date="2023-01-01", days=365)
    train_df, test_df = time_split(df)
    X_train, y_train = build_features(train_df)
    X_test, _ = build_features(test_df)
    model = get_models()["RandomForest"].fit(X_train, y_train)
    preds = model.predict(X_test)
    assert (preds > 0).all()


def test_api_health_returns_200():
    """Start the API in a background thread and call /health with requests.
    /health answers 200 even if no model is registered yet (status 'no_model')."""
    from app.api import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):                      # wait up to ~20 s for startup
            if server.started:
                break
            time.sleep(0.2)
        response = requests.get("http://127.0.0.1:8765/health", timeout=10)
        assert response.status_code == 200
        assert "status" in response.json()
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_failed_model_reload_keeps_current_model(monkeypatch):
    """A registry failure must not discard the model already serving requests."""
    from fastapi.testclient import TestClient
    from app import api

    original_state = api.state.copy()
    current_model = object()
    api.state.update(model=current_model, version=7, model_type="test-model", error=None)

    def fail_to_load_champion():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(api, "load_champion", fail_to_load_champion)
    try:
        with TestClient(api.app) as client:
            response = client.post("/reload-model")

        assert response.status_code == 503
        assert "registry unavailable" in response.json()["detail"]
        assert api.state["model"] is current_model
        assert api.state["version"] == 7
    finally:
        api.state.clear()
        api.state.update(original_state)
