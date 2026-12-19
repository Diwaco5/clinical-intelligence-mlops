from fastapi.testclient import TestClient
from src.api import app

def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["rag_index_ready"] is True

def test_high_risk_patient_triggers_citations_and_trial():
    with TestClient(app) as client:
        payload = {
            "patient_id": "PT_0014",
            "heart_rate": 112.0,
            "map_mmhg": 60.0,
            "lactate_mmol": 3.1,
            "hr_6h_mean": 106.0,
            "hr_6h_max": 114.0,
            "map_6h_min": 59.0,
            "lactate_6h_mean": 2.7,
            "lactate_1h_delta": 0.3,
            "hr_1h_delta": 4.0,
        }
        res = client.post("/assess-patient", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["risk_tier"] == "HIGH_RISK"
        assert len(body["citations"]) >= 1
        assert body["human_review_required"] is True

def test_invalid_physiological_vitals_rejected():
    with TestClient(app) as client:
        bad_payload = {
            "patient_id": "PT_9999",
            "heart_rate": 450.0,
            "map_mmhg": 75.0,
            "lactate_mmol": 1.1,
            "hr_6h_mean": 80.0,
            "hr_6h_max": 85.0,
            "map_6h_min": 72.0,
            "lactate_6h_mean": 1.0,
        }
        res = client.post("/assess-patient", json=bad_payload)
        assert res.status_code == 422
