# ============================================================
# tests/test_api.py
# Pytest suite for Predictive Maintenance FastAPI
# ============================================================
import pytest
from fastapi.testclient import TestClient
from api.main import app

# TestClient: ASGI app ko bina server chalaye call karta hai
client = TestClient(app)

# ---------- Valid payloads (reuse) ----------
FAULTY_PAYLOAD = {
    "temperature": 140, "pressure": 50, "vibration": 4.5,
    "humidity": 70, "equipment": "Turbine", "location": "Houston"
}
NORMAL_PAYLOAD = {
    "temperature": 65, "pressure": 35, "vibration": 1.2,
    "humidity": 50, "equipment": "Pump", "location": "Atlanta"
}


# ============================================================
# 1. HEALTH CHECK
# ============================================================
def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ============================================================
# 2. MODEL INFO ENDPOINT
# ============================================================
def test_model_info():
    r = client.get("/v1/model-info")
    assert r.status_code == 200
    data = r.json()
    assert "features" in data
    assert "equipment" in data
    assert "location" in data
    assert len(data["features"]) == 10


# ============================================================
# 3. HAPPY PATH — PARAMETRIZED
# ============================================================
@pytest.mark.parametrize("payload,expected", [
    (FAULTY_PAYLOAD, 1),
    (NORMAL_PAYLOAD, 0),
])
def test_predict(payload, expected):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["faulty"] == expected
    assert 0.0 <= body["fault_probability"] <= 1.0
    assert body["status"] in ("FAULTY", "NORMAL")
    # status must match faulty
    assert body["status"] == ("FAULTY" if expected else "NORMAL")


# ============================================================
# 4. INVALID EQUIPMENT → 400
# ============================================================
def test_invalid_equipment():
    r = client.post("/predict", json={
        "temperature": 70, "pressure": 35, "vibration": 1.2,
        "humidity": 50, "equipment": "Boiler", "location": "Atlanta"
    })
    assert r.status_code == 400
    assert "equipment must be one of" in r.json()["detail"]


# ============================================================
# 5. INVALID LOCATION → 400
# ============================================================
def test_invalid_location():
    r = client.post("/predict", json={
        "temperature": 70, "pressure": 35, "vibration": 1.2,
        "humidity": 50, "equipment": "Pump", "location": "Delhi"
    })
    assert r.status_code == 400
    assert "location must be one of" in r.json()["detail"]


# ============================================================
# 6. OUT-OF-RANGE VALUES → 422 (Pydantic)
# ============================================================
@pytest.mark.parametrize("field,value", [
    ("temperature", 999),    # > lt=300
    ("temperature", -999),   # < gt=-50
    ("pressure", -5),        # < gt=0
    ("humidity", 150),       # > lt=100
    ("vibration", 99),       # > lt=20
])
def test_out_of_range(field, value):
    payload = dict(NORMAL_PAYLOAD)
    payload[field] = value
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


# ============================================================
# 7. MISSING FIELDS → 422
# ============================================================
def test_missing_field():
    r = client.post("/predict", json={"temperature": 70, "pressure": 35})
    assert r.status_code == 422


# ============================================================
# 8. WRONG TYPE → 422
# ============================================================
def test_wrong_type():
    r = client.post("/predict", json={
        "temperature": "hot", "pressure": 35, "vibration": 1.2,
        "humidity": 50, "equipment": "Pump", "location": "Atlanta"
    })
    assert r.status_code == 422


# ============================================================
# 9. BASELINE CATEGORIES (drop_first=True check)
#    Compressor & Atlanta are baselines => all one-hot = 0
# ============================================================
def test_baseline_equipment_location():
    r = client.post("/predict", json={
        "temperature": 70, "pressure": 35, "vibration": 1.2,
        "humidity": 50, "equipment": "Compressor", "location": "Atlanta"
    })
    assert r.status_code == 200
    body = r.json()
    assert body["faulty"] in (0, 1)


# ============================================================
# 10. CASE SENSITIVITY — lowercase should fail
# ============================================================
def test_case_sensitive_equipment():
    r = client.post("/predict", json={
        "temperature": 70, "pressure": 35, "vibration": 1.2,
        "humidity": 50, "equipment": "turbine", "location": "Atlanta"
    })
    assert r.status_code == 400


# ============================================================
# 11. BOUNDARY VALUES (valid edge cases)
# ============================================================
@pytest.mark.parametrize("field,value", [
    ("temperature", -49.9),
    ("temperature", 299.9),
    ("pressure", 0.1),
    ("humidity", 0.1),
])
def test_boundary_values(field, value):
    payload = dict(NORMAL_PAYLOAD)
    payload[field] = value
    r = client.post("/predict", json=payload)
    assert r.status_code == 200