from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from absl import logging as absl_logging
absl_logging.set_verbosity(absl_logging.ERROR)


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
META_PATH = MODEL_DIR / "metadata.json"
MODEL_PATH = MODEL_DIR / "student_performance.keras"

app = FastAPI(
    title="Student Performance Predictor API",
    description="Predict Low, Medium, or High student performance from academic and study-related features.",
    version="1.0.0"
)

class StudentFeatures(BaseModel):
    age: float = Field(ge=10, le=100)
    attendance_pct: float = Field(ge=0, le=100)
    study_hours_per_week: float = Field(ge=0, le=100)
    previous_score: float = Field(ge=0, le=100)
    assignment_completion_pct: float = Field(ge=0, le=100)
    internal_assessment_score: float = Field(ge=0, le=100)
    participation_score: float = Field(ge=0, le=10)
    sleep_hours_per_day: float = Field(ge=0, le=24)
    extracurricular_hours_per_week: float = Field(ge=0, le=100)
    failed_subjects: float = Field(ge=0, le=30)

def load_artifacts():
    if not META_PATH.exists() or not MODEL_PATH.exists():
        raise RuntimeError("Model files are missing. Run 'python train_model.py' first.")
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    model = tf.keras.models.load_model(MODEL_PATH)
    imputer = joblib.load(MODEL_DIR / "imputer.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    return meta, model, imputer, scaler, encoder

@app.get("/")
def root():
    return {"message": "Student Performance Predictor API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists() and META_PATH.exists()}

@app.post("/predict")
def predict(student: StudentFeatures):
    try:
        meta, model, imputer, scaler, encoder = load_artifacts()
        payload = student.model_dump() if hasattr(student, "model_dump") else student.dict()
        row = pd.DataFrame([[payload[f] for f in meta["feature_columns"]]], columns=meta["feature_columns"])
        scaled = scaler.transform(imputer.transform(row))
        probs = model.predict(scaled, verbose=0)[0]
        idx = int(np.argmax(probs))
        return {
            "success": True,
            "predicted_performance": str(encoder.inverse_transform([idx])[0]),
            "probabilities": {
                str(encoder.classes_[i]): round(float(probs[i]), 6)
                for i in range(len(encoder.classes_))
            },
            "note": "This is an estimate for educational support, not a guaranteed outcome."
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
