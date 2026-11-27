live : https://student-performance-ann-project-1.onrender.com/#ai-based-student-performance-risk-predictor

<<<<<<< HEAD
# AI-Based Student Performance Risk Predictor

A beginner-friendly ANN + machine-learning project based on the supplied Month 3 project brief and CSV dataset.

## Features
- Loads and inspects the supplied 15,000-row CSV dataset.
- Removes the non-predictive `student_id` column from model inputs.
- Handles missing numeric feature values and scales features.
- Trains a Logistic Regression baseline and a feed-forward ANN in TensorFlow/Keras.
- Evaluates the ANN using accuracy, precision, recall, F1-score and a confusion matrix.
- Saves the ANN, scaler, label encoder and metadata.
- Provides a Streamlit prediction interface.
- Provides a FastAPI JSON prediction endpoint.
- Saves evaluation reports and training charts in `reports/`.

## Project structure
```text
student-performance-ann/
├── data/
│   └── month_3_ann_student_performance_dataset_15000.csv
├── notebooks/
│   └── ann_training.ipynb
├── models/                 # created by training
├── reports/                # created by training
├── train_model.py
├── app.py
├── api.py
├── requirements.txt
└── README.md
```

## Requirements
Recommended: Python 3.11 on Windows, macOS, or Linux. TensorFlow installation support depends on the operating system and Python version. If installation fails, check the current TensorFlow installation instructions for your platform.

## Setup in VS Code (Windows PowerShell)
Open this folder in VS Code, then open **Terminal → New Terminal**.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the `py -3.11` command is unavailable, install a TensorFlow-supported Python version and use `python` instead.

## Train and evaluate the models
```powershell
python train_model.py
```

Training creates:
- `models/student_performance.keras`
- `models/imputer.joblib`
- `models/scaler.joblib`
- `models/label_encoder.joblib`
- `models/logistic_regression.joblib`
- `models/metadata.json`
- `reports/evaluation_report.txt`
- `reports/ann_confusion_matrix.png`
- `reports/training_accuracy.png`
- `reports/training_loss.png`

Use the actual metrics printed by your run in your report. Do not claim a specific accuracy before running the code.

## Start the prediction website
Train the model first, then run:

```powershell
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser and enter the student features.

## Start the API
Open a second VS Code terminal, activate `.venv`, and run:

```powershell
uvicorn api:app --reload
```

- API home: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Prediction endpoint: `POST http://127.0.0.1:8000/predict`

Example JSON body:
```json
{
  "age": 19,
  "attendance_pct": 82.0,
  "study_hours_per_week": 10.0,
  "previous_score": 71.0,
  "assignment_completion_pct": 80.0,
  "internal_assessment_score": 68.0,
  "participation_score": 7.0,
  "sleep_hours_per_day": 7.0,
  "extracurricular_hours_per_week": 3.0,
  "failed_subjects": 0
}
```

## How the ANN works
- **Input layer:** receives the 10 numerical student features.
- **Hidden layers:** Dense layers use ReLU to learn non-linear patterns; Dropout helps reduce overfitting.
- **Output layer:** Softmax returns a probability for each target class.
- **Loss:** sparse categorical cross-entropy for multi-class classification.
- **Optimizer:** Adam updates the network weights.
- **Forward propagation:** computes predicted class probabilities.
- **Backpropagation:** uses gradients from the loss to update weights.

## Evaluation
The dataset is split into 80% training and 20% test data with stratification. StandardScaler is fitted only on training data to avoid leaking test information. Logistic Regression and ANN use the same scaled split for comparison. Reports include precision, recall, F1-score and confusion matrix.

## Important limitations
- This dataset is for project learning. Model predictions may be inaccurate and should not be treated as facts about a student.
- Do not use predictions as the sole basis for high-stakes decisions, grading, or penalties.
- Probability outputs are model scores and are not necessarily calibrated probabilities.
- The code expects the supplied dataset column names and target `performance_category`.
=======
# student-performance-ann-project
>>>>>>> 6f7c525e21d7784d9ba73585048dd21766cebf74
