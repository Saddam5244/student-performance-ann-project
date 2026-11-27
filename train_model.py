from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "month_3_ann_student_performance_dataset_15000.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "performance_category"
DROP_COLUMNS = ["student_id", TARGET]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place the CSV file in the project's data/ folder."
        )

    # Reproducibility
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    df = pd.read_csv(DATA_PATH)
    print("=" * 60)
    print("AI-BASED STUDENT PERFORMANCE RISK PREDICTOR")
    print("=" * 60)
    print(f"Dataset shape: {df.shape}")
    print("\nFirst 5 rows:\n", df.head())
    print("\nMissing values:\n", df.isnull().sum())
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing. Available columns: {df.columns.tolist()}")
    print("\nTarget distribution:\n", df[TARGET].value_counts())

    # Remove rows with missing target; fill numeric feature gaps with medians.
    df = df.dropna(subset=[TARGET]).copy()
    feature_columns = [c for c in df.columns if c not in DROP_COLUMNS]
    X = df[feature_columns].copy()
    y_text = df[TARGET].astype(str)

    # This dataset is expected to have numeric input features.
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    class_names = label_encoder.classes_.tolist()
    print("\nInput features:", feature_columns)
    print("Classes:", class_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    # Baseline model: Logistic Regression
    baseline = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    baseline.fit(X_train_scaled, y_train)
    baseline_pred = baseline.predict(X_test_scaled)

    # Feed-forward Artificial Neural Network
    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),
        Dense(32, activation="relu"),
        Dropout(0.15),
        Dense(16, activation="relu"),
        Dense(len(class_names), activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    early_stop = EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.20,
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    probabilities = model.predict(X_test_scaled, verbose=0)
    ann_pred = np.argmax(probabilities, axis=1)

    # Evaluation reports
    baseline_acc = accuracy_score(y_test, baseline_pred)
    ann_acc = accuracy_score(y_test, ann_pred)
    print("\nBASELINE — LOGISTIC REGRESSION")
    print(f"Accuracy: {baseline_acc:.4f}")
    print(classification_report(
        y_test, baseline_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0
    ))
    print("\nANN RESULTS")
    print(f"Accuracy: {ann_acc:.4f}")
    report_text = classification_report(
        y_test, ann_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0
    )
    print(report_text)

    with open(REPORT_DIR / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("AI-Based Student Performance Risk Predictor\n")
        f.write(f"Dataset rows used: {len(df)}\n")
        f.write(f"Features: {feature_columns}\n")
        f.write(f"Classes: {class_names}\n\n")
        f.write(f"Logistic Regression accuracy: {baseline_acc:.4f}\n")
        f.write(classification_report(
            y_test, baseline_pred, labels=np.arange(len(class_names)),
            target_names=class_names, zero_division=0
        ))
        f.write(f"\nANN accuracy: {ann_acc:.4f}\n")
        f.write(report_text)

    # Confusion matrix figure
    cm = confusion_matrix(y_test, ann_pred, labels=np.arange(len(class_names)))
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("ANN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "ann_confusion_matrix.png", dpi=160)
    plt.close()

    # Training curves
    plt.figure(figsize=(7, 5))
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("ANN Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "training_accuracy.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ANN Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "training_loss.png", dpi=160)
    plt.close()

    # Save all artifacts required by app.py and api.py.
    model.save(MODEL_DIR / "student_performance.keras")
    joblib.dump(imputer, MODEL_DIR / "imputer.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    joblib.dump(baseline, MODEL_DIR / "logistic_regression.joblib")
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "feature_columns": feature_columns,
            "class_names": class_names,
            "target": TARGET,
            "random_state": RANDOM_STATE
        }, f, indent=2)

    print("\nTraining complete.")
    print(f"Logistic Regression accuracy: {baseline_acc:.4f}")
    print(f"ANN accuracy: {ann_acc:.4f}")
    print(f"Saved model and preprocessing files to: {MODEL_DIR}")
    print(f"Saved evaluation report and charts to: {REPORT_DIR}")
    print("\nNote: Results are estimates based on this dataset; do not use them as the sole basis for student decisions.")

if __name__ == "__main__":
    main()
