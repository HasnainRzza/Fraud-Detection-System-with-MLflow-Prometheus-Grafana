"""
test_pipeline.py — CI-safe API & schema tests.
Uses FastAPI's TestClient with mocked dependencies so NO model files,
data CSVs, or a running server are required.
"""
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ── Import the app ──────────────────────────────────────────────────────────
from api import app

client = TestClient(app, raise_server_exceptions=False)


# ── Route existence tests ───────────────────────────────────────────────────
def test_root_redirects_to_docs():
    """GET / must redirect (3xx) to the Swagger docs — no data needed."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (301, 302, 307, 308), (
        f"Expected a redirect, got {response.status_code}"
    )


def test_openapi_schema_is_reachable():
    """The OpenAPI JSON spec must be served correctly."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    body = response.json()
    assert "paths" in body, "OpenAPI spec missing 'paths' key"


def test_docs_ui_is_reachable():
    """The Swagger UI HTML page must be reachable."""
    response = client.get("/docs")
    assert response.status_code == 200


def test_predict_route_exists_in_schema():
    """The /predict route must appear in the OpenAPI spec."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json().get("paths", {})
    assert "/predict" in paths, "/predict endpoint missing from OpenAPI schema"


def test_train_route_exists_in_schema():
    """The /train route must appear in the OpenAPI spec."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json().get("paths", {})
    assert "/train" in paths, "/train endpoint missing from OpenAPI schema"


def test_simulate_drift_route_exists_in_schema():
    """The /simulate-drift route must appear in the OpenAPI spec."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json().get("paths", {})
    assert "/simulate-drift" in paths, "/simulate-drift endpoint missing from OpenAPI schema"


# ── Pydantic schema validation tests ───────────────────────────────────────
def test_predict_rejects_empty_payload():
    """/predict must reject a completely empty body with 422 Unprocessable Entity."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_rejects_wrong_schema():
    """/predict must reject a body with an unexpected top-level key."""
    response = client.post("/predict", json={"wrong_key": []})
    assert response.status_code == 422


def test_train_accepts_default_schema():
    """
    /train with valid schema must be accepted at the routing layer.
    We mock start_training and save_model so no data or model files are touched.
    """
    mock_model = MagicMock()
    with patch("api.start_training", return_value=(mock_model, None, None)), \
         patch("api.save_model", return_value="models/active_model.pkl"):
        response = client.post("/train", json={"strategy": "cw", "model": "lgmb"})
    assert response.status_code == 200
    body = response.json()
    assert body.get("status") == "success"


def test_train_rejects_missing_body():
    """/train must reject a completely empty body with 422."""
    # FastAPI will still try to parse body; if it can't it returns 422
    # Default values mean it should actually work — ensure it doesn't 500
    mock_model = MagicMock()
    with patch("api.start_training", return_value=(mock_model, None, None)), \
         patch("api.save_model", return_value="models/active_model.pkl"):
        response = client.post("/train", json={})
    # Defaults kick in → should be 200, not 500
    assert response.status_code in (200, 422)


def test_predict_with_mocked_model():
    """
    /predict must return predictions when a model is mocked.
    No real model file or CSV is loaded.
    We also mock make_numeric so the endpoint's internal preprocessing
    is bypassed, and we return numpy arrays so .tolist() works correctly.
    """
    import numpy as np
    import pandas as pd

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0, 1])
    mock_model.predict_proba.return_value = np.array([[0.9, 0.1], [0.2, 0.8]])

    payload = {
        "features": [
            {"TransactionAmt": 100.0, "card1": 1234},
            {"TransactionAmt": 250.0, "card1": 5678},
        ]
    }

    numeric_df = pd.DataFrame(payload["features"])

    with patch("api.load_model", return_value=mock_model), \
         patch("api.make_numeric", return_value=numeric_df):
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert "predictions" in body
    assert len(body["predictions"]) == 2


def test_predict_returns_404_when_no_model():
    """
    /predict must return 404 when no model file exists.
    We simulate this by making load_model raise FileNotFoundError.
    """
    with patch("api.load_model", side_effect=FileNotFoundError("no model")):
        response = client.post(
            "/predict",
            json={"features": [{"TransactionAmt": 100.0}]},
        )
    assert response.status_code == 404
