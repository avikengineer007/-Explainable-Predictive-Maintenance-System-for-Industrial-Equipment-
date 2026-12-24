"""Tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_and_metrics():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    data = m_resp.json()
    assert "ai4i" in data and "cmapss" in data


def test_predict_failure_and_validation():
    payload = {
        "equipment_id": "M-TEST-1",
        "Type": "M",
        "air_temperature_K": 300.0,
        "process_temperature_K": 310.0,
        "rotational_speed_rpm": 1500.0,
        "torque_Nm": 40.0,
        "tool_wear_min": 120.0,
    }
    resp = client.post("/predict/failure", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["health_score"] <= 100.0
    assert "plain_english" in body["explanation"]
    assert "not the proven physical cause" in body["explanation"]["disclaimer"]

    # Invalid negative torque should be rejected
    bad_payload = dict(payload, torque_Nm=-10.0)
    bad_resp = client.post("/predict/failure", json=bad_payload)
    assert bad_resp.status_code == 422
