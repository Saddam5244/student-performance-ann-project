
# ============================================================
# AI-BASED STUDENT PERFORMANCE RISK PREDICTOR
# ANN Training Script
# ============================================================

# IMPORTANT: Set TensorFlow logging level BEFORE importing TensorFlow
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress Abseil logging
from absl import logging as absl_logging
absl_logging.set_verbosity(absl_logging.ERROR)

# TensorFlow imports (only once)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


# ============================================================
# PROJECT PATHS & CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "month_3_ann_student_performance_dataset_15000.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

TARGET = "performance_category"

DROP_COLUMNS = ["student_id", TARGET]


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place the CSV file inside the project's data/ folder."
        )

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("AI-BASED STUDENT PERFORMANCE RISK PREDICTOR")
    print("=" * 60)

    print(f"Dataset shape: {df.shape}")

    print("\nFirst 5 rows:\n")
    print(df.head())

    print("\nMissing values:\n")
    print(df.isnull().sum())

    # --------------------------------------------------------
    # Check target column
    # --------------------------------------------------------

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    print("\nTarget distribution:\n")
    print(df[TARGET].value_counts())

    # --------------------------------------------------------
    # Data cleaning
    # --------------------------------------------------------

    df = df.dropna(subset=[TARGET]).copy()

    feature_columns = [
        column for column in df.columns
        if column not in DROP_COLUMNS
    ]

    X = df[feature_columns].copy()

    y_text = df[TARGET].astype(str)

    # Convert features to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinity values with missing values
    X = X.replace([np.inf, -np.inf], np.nan)

    # --------------------------------------------------------
    # Encode target labels
    # --------------------------------------------------------

    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y_text)

    class_names = label_encoder.classes_.tolist()

    print("\nInput features:")
    print(feature_columns)

    print("\nClasses:")
    print(class_names)

    # --------------------------------------------------------
    # Train-test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # --------------------------------------------------------
    # Missing value handling
    # --------------------------------------------------------

    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)

    X_test_imputed = imputer.transform(X_test)

    # --------------------------------------------------------
    # Feature scaling
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_imputed)

    X_test_scaled = scaler.transform(X_test_imputed)

    # ========================================================
    # BASELINE MODEL: LOGISTIC REGRESSION
    # ========================================================

    print("\nTraining Logistic Regression baseline...")

    baseline = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )

    baseline.fit(X_train_scaled, y_train)

    baseline_pred = baseline.predict(X_test_scaled)

    # ========================================================
    # ARTIFICIAL NEURAL NETWORK MODEL
    # ========================================================

    print("\nBuilding Artificial Neural Network...")

    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),

        Dense(32, activation="relu"),

        Dropout(0.15),

        Dense(16, activation="relu"),

        Dense(
            len(class_names),
            activation="softmax"
        )
    ])

    # --------------------------------------------------------
    # Compile ANN
    # --------------------------------------------------------

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    # --------------------------------------------------------
    # Train ANN
    # --------------------------------------------------------

    print("\nStarting ANN training...\n")

    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.20,
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    probabilities = model.predict(
        X_test_scaled,
        verbose=0
    )

    ann_pred = np.argmax(
        probabilities,
        axis=1
    )

    # ========================================================
    # MODEL EVALUATION
    # ========================================================

    baseline_acc = accuracy_score(
        y_test,
        baseline_pred
    )

    ann_acc = accuracy_score(
        y_test,
        ann_pred
    )

    # --------------------------------------------------------
    # Logistic Regression report
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("BASELINE — LOGISTIC REGRESSION")
    print("=" * 60)

    print(f"Accuracy: {baseline_acc:.4f}")

    baseline_report = classification_report(
        y_test,
        baseline_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print(baseline_report)

    # --------------------------------------------------------
    # ANN report
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ANN RESULTS")
    print("=" * 60)

    print(f"Accuracy: {ann_acc:.4f}")

    report_text = classification_report(
        y_test,
        ann_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print(report_text)

    # ========================================================
    # SAVE EVALUATION REPORT
    # ========================================================

    report_path = REPORT_DIR / "evaluation_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "AI-Based Student Performance Risk Predictor\n"
        )

        file.write(
            f"Dataset rows used: {len(df)}\n"
        )

        file.write(
            f"Features: {feature_columns}\n"
        )

        file.write(
            f"Classes: {class_names}\n\n"
        )

        file.write(
            f"Logistic Regression accuracy: {baseline_acc:.4f}\n"
        )

        file.write(baseline_report)

        file.write(
            f"\nANN accuracy: {ann_acc:.4f}\n"
        )

        file.write(report_text)

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test,
        ann_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("ANN Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "ann_confusion_matrix.png",
        dpi=160
    )

    plt.close()

    # ========================================================
    # TRAINING ACCURACY GRAPH
    # ========================================================

    plt.figure(figsize=(7, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.title(
        "ANN Training and Validation Accuracy"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "training_accuracy.png",
        dpi=160
    )

    plt.close()

    # ========================================================
    # TRAINING LOSS GRAPH
    # ========================================================

    plt.figure(figsize=(7, 5))

    plt.plot(
        history.history["loss"],
        label="Training loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        "ANN Training and Validation Loss"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "training_loss.png",
        dpi=160
    )

    plt.close()

    # ========================================================
    # SAVE MODEL & PREPROCESSING ARTIFACTS
    # ========================================================

    print("\nSaving model and preprocessing artifacts...")

    # Save ANN model
    model.save(
        MODEL_DIR / "student_performance.keras"
    )

    # Save imputer
    joblib.dump(
        imputer,
        MODEL_DIR / "imputer.joblib"
    )

    # Save scaler
    joblib.dump(
        scaler,
        MODEL_DIR / "scaler.joblib"
    )

    # Save label encoder
    joblib.dump(
        label_encoder,
        MODEL_DIR / "label_encoder.joblib"
    )

    # Save baseline model
    joblib.dump(
        baseline,
        MODEL_DIR / "logistic_regression.joblib"
    )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {
        "feature_columns": feature_columns,
        "class_names": class_names,
        "target": TARGET,
        "random_state": RANDOM_STATE
    }

    with open(
        MODEL_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"Logistic Regression accuracy: {baseline_acc:.4f}"
    )

    print(
        f"ANN accuracy: {ann_acc:.4f}"
    )

    print(
        f"\nSaved model and preprocessing files to:\n{MODEL_DIR}"
    )

    print(
        f"\nSaved evaluation reports and graphs to:\n{REPORT_DIR}"
    )

    print("\nGenerated files:")

    print("- student_performance.keras")
    print("- imputer.joblib")
    print("- scaler.joblib")
    print("- label_encoder.joblib")
    print("- logistic_regression.joblib")
    print("- metadata.json")

    print("\nReports:")

    print("- evaluation_report.txt")
    print("- ann_confusion_matrix.png")
    print("- training_accuracy.png")
    print("- training_loss.png")

    print(
        "\nNote: Results are estimates based on this dataset. "
        "Do not use predictions as the sole basis for student decisions."
    )


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
