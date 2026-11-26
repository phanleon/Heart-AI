"""Unit & integration tests for Phase 7 FastAPI endpoints and Pydantic clinical validation [RULE-05]."""
import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

VALID_PATIENT = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 145,
    "chol": 255,
    "fbs": 0,
    "restecg": 2,
    "thalach": 132,
    "exang": 1,
    "oldpeak": 2.2,
    "slope": 2,
    "ca": 2,
    "thal": 7,
    "ap_hi": 145,
    "ap_lo": 92,
}


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True


def test_predict_binary_valid_200():
    resp = client.post("/predict/binary", json=VALID_PATIENT)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["probability"] <= 1.0
    assert data["risk_level"] in ("Low", "Medium", "High")
    assert 0.10 <= data["threshold_used"] <= 0.90


def test_predict_multiclass_valid_200():
    resp = client.post("/predict/multiclass", json=VALID_PATIENT)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in (0, 1, 2, 3, 4)
    assert len(data["probabilities"]) == 5
    assert np.isclose(sum(data["probabilities"]), 1.0, atol=1e-4)


def test_explain_endpoint_valid_200():
    resp = client.post("/explain", json=VALID_PATIENT)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["top_features"]) == 5
    assert 0.0 <= data["predicted_probability"] <= 1.0


def test_invalid_negative_blood_pressure_returns_422():
    bad_patient = dict(VALID_PATIENT)
    bad_patient["trestbps"] = -120
    resp = client.post("/predict/binary", json=bad_patient)
    assert resp.status_code == 422


def test_invalid_ap_hi_le_ap_lo_returns_422():
    bad_patient = dict(VALID_PATIENT)
    bad_patient["ap_hi"] = 85
    bad_patient["ap_lo"] = 110
    resp = client.post("/predict/binary", json=bad_patient)
    assert resp.status_code == 422


def test_invalid_cholesterol_and_age_returns_422():
    bad_patient = dict(VALID_PATIENT)
    bad_patient["age"] = 5
    bad_patient["chol"] = 0
    resp = client.post("/predict/binary", json=bad_patient)
    assert resp.status_code == 422
