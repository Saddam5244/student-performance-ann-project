from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import tensorflow as tf
import os

# TensorFlow logging suppress
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from absl import logging as absl_logging
absl_logging.set_verbosity(absl_logging.ERROR)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
META_PATH = MODEL_DIR / "metadata.json"
MODEL_PATH = MODEL_DIR / "student_performance.keras"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("🎓 AI-Based Student Performance Risk Predictor")
st.write("Enter a student's academic and study-related information to estimate a performance category.")

if not META_PATH.exists() or not MODEL_PATH.exists():
    st.error("Trained model files are missing. First run: python train_model.py")
    st.stop()

@st.cache_resource
def load_artifacts():
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    model = tf.keras.models.load_model(MODEL_PATH)
    imputer = joblib.load(MODEL_DIR / "imputer.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    return meta, model, imputer, scaler, encoder

meta, model, imputer, scaler, encoder = load_artifacts()
features = meta["feature_columns"]

# Defaults and sensible UI ranges for this supplied dataset.
defaults = {
    "age": (18, 10, 100),
    "attendance_pct": (75.0, 0.0, 100.0),
    "study_hours_per_week": (10.0, 0.0, 100.0),
    "previous_score": (65.0, 0.0, 100.0),
    "assignment_completion_pct": (80.0, 0.0, 100.0),
    "internal_assessment_score": (65.0, 0.0, 100.0),
    "participation_score": (6.0, 0.0, 10.0),
    "sleep_hours_per_day": (7.0, 0.0, 24.0),
    "extracurricular_hours_per_week": (3.0, 0.0, 100.0),
    "failed_subjects": (0, 0, 30),
}
labels = {
    "age": "Age",
    "attendance_pct": "Attendance (%)",
    "study_hours_per_week": "Study hours per week",
    "previous_score": "Previous score",
    "assignment_completion_pct": "Assignment completion (%)",
    "internal_assessment_score": "Internal assessment score",
    "participation_score": "Participation score (0–10)",
    "sleep_hours_per_day": "Sleep hours per day",
    "extracurricular_hours_per_week": "Extracurricular hours per week",
    "failed_subjects": "Number of failed subjects",
}

values = {}
with st.form("student_input_form"):
    st.subheader("Student information")
    cols = st.columns(2)
    for i, feature in enumerate(features):
        default, minimum, maximum = defaults.get(feature, (0.0, -100000.0, 100000.0))
        label = labels.get(feature, feature.replace("_", " ").title())
        with cols[i % 2]:
            if feature in ("age", "failed_subjects"):
                values[feature] = st.number_input(
                    label, min_value=int(minimum), max_value=int(maximum),
                    value=int(default), step=1
                )
            else:
                values[feature] = st.number_input(
                    label, min_value=float(minimum), max_value=float(maximum),
                    value=float(default), step=0.5
                )
    submitted = st.form_submit_button("Predict performance", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([[values[f] for f in features]], columns=features)
    input_scaled = scaler.transform(imputer.transform(input_df))
    probs = model.predict(input_scaled, verbose=0)[0]
    predicted_index = int(np.argmax(probs))
    predicted_class = encoder.inverse_transform([predicted_index])[0]
    st.subheader(f"Predicted performance: {predicted_class}")
    st.caption("The probabilities are model estimates, not guarantees.")
    prob_df = pd.DataFrame({
        "Performance category": encoder.classes_,
        "Probability": probs
    }).sort_values("Probability", ascending=False)
    for _, row in prob_df.iterrows():
        st.write(f"**{row['Performance category']}** — {row['Probability']:.1%}")
        st.progress(float(row["Probability"]))

st.divider()
st.caption("Educational support tool only. Predictions should not be used alone to label, penalize, or make high-stakes decisions about students.")
