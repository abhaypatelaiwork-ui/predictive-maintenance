# ============================================================
# api/main.py — FastAPI with MLflow Model Registry loading
# ============================================================
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import os, logging
import pandas as pd
import joblib

# --- MLflow imports ---
import mlflow
import mlflow.sklearn

# ============================================================
# CONFIG
# ============================================================
MODEL_NAME   = os.getenv("MODEL_NAME", "predictive-maintenance-model")
MODEL_STAGE  = os.getenv("MODEL_STAGE", "Production")
MLFLOW_URI   = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MODEL_PATH   = Path(__file__).parent.parent / "models" / "model.pkl"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger("pm-api")

app = FastAPI(title="Predictive Maintenance API", version="1.0")

# ============================================================
# LOAD MODEL — Registry first, then fallback to joblib
# ============================================================
mlflow.set_tracking_uri(MLFLOW_URI)

MODEL = SCALER = None
FEATURES = EQUIPMENT = LOCATION = None
LOADED_FROM = None

try:
    uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    MODEL = mlflow.sklearn.load_model(uri)
    LOADED_FROM = f"mlflow:{uri}"
    logger.info(f"✅ Loaded model from MLflow Registry: {uri}")
except Exception as e:
    logger.warning(f"⚠️ MLflow load failed ({e}) — falling back to joblib")

if MODEL is None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Neither MLflow nor {MODEL_PATH} found.")
    bundle = joblib.load(MODEL_PATH)
    MODEL     = bundle["model"]
    SCALER    = bundle["scaler"]
    FEATURES  = bundle["features"]
    EQUIPMENT = bundle["equipment"]
    LOCATION  = bundle["location"]
    LOADED_FROM = f"joblib:{MODEL_PATH}"
    logger.info(f"✅ Loaded model from joblib: {MODEL_PATH}")
else:
    # Load schema artifacts from local bundle (feature list, categories)
    bundle = joblib.load(MODEL_PATH)
    SCALER    = bundle["scaler"]
    FEATURES  = bundle["features"]
    EQUIPMENT = bundle["equipment"]
    LOCATION  = bundle["location"]

logger.info(f"Model source: {LOADED_FROM}")
logger.info(f"Features ({len(FEATURES)}): {FEATURES}")

# ============================================================
# SCHEMAS
# ============================================================
class SensorInput(BaseModel):
    temperature: float = Field(..., gt=-50, lt=300, examples=[140])
    pressure:    float = Field(..., gt=0,   lt=200, examples=[50])
    vibration:   float = Field(..., gt=-10, lt=20,  examples=[4.5])
    humidity:    float = Field(..., gt=0,   lt=100, examples=[70])
    equipment:   str   = Field(..., examples=["Turbine"])
    location:    str   = Field(..., examples=["Houston"])

class PredictionOut(BaseModel):
    faulty:            int
    fault_probability: float
    status:            str

# ============================================================
# FEATURE BUILDER (exact match with training one-hot)
# ============================================================
def build_features(p: SensorInput) -> pd.DataFrame:
    row = {
        "temperature": p.temperature,
        "pressure":    p.pressure,
        "vibration":   p.vibration,
        "humidity":    p.humidity,
    }
    # drop_first=True => Compressor is baseline (all 0s)
    row["equipment_Pump"]    = int(p.equipment == "Pump")
    row["equipment_Turbine"] = int(p.equipment == "Turbine")

    # drop_first=True => Atlanta is baseline
    row["location_Chicago"]       = int(p.location == "Chicago")
    row["location_Houston"]       = int(p.location == "Houston")
    row["location_New York"]      = int(p.location == "New York")
    row["location_San Francisco"] = int(p.location == "San Francisco")

    return pd.DataFrame([row])[FEATURES]

# ============================================================
# ENDPOINTS
# ============================================================
@app.get("/health")
def health():
    return {"status": "ok", "model_source": LOADED_FROM}

@app.get("/v1/model-info")
def model_info():
    return {
        "model_type":       type(MODEL).__name__,
        "n_estimators":     getattr(MODEL, "n_estimators", None),
        "loaded_from":      LOADED_FROM,
        "features":         FEATURES,
        "equipment":        EQUIPMENT,
        "location":         LOCATION,
        "sklearn_version":  __import__("sklearn").__version__,
        "mlflow_uri":       MLFLOW_URI,
    }

@app.post("/predict", response_model=PredictionOut)
def predict(p: SensorInput):
    if p.equipment not in EQUIPMENT:
        raise HTTPException(400, f"equipment must be one of {EQUIPMENT}")
    if p.location not in LOCATION:
        raise HTTPException(400, f"location must be one of {LOCATION}")

    X  = build_features(p)
    Xs = SCALER.transform(X)
    prob = float(MODEL.predict_proba(Xs)[0][1])
    pred = int(prob >= 0.5)

    logger.info(f"predict | {p.equipment} @ {p.location} | prob={prob:.3f} | {pred}")
    return PredictionOut(
        faulty=pred,
        fault_probability=round(prob, 4),
        status="FAULTY" if pred else "NORMAL",
    )