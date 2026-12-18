from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "datasets" / "processed" / "ecg_features.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "evaluation" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(DATA_FILE)

X = data.drop(columns=["label", "patient_id", "ecg_id", "strat_fold"])
y = data["label"]
groups = data["patient_id"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("Training ECG Random Forest model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

results = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1 Score": f1_score(y_test, predictions, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, probabilities),
}

print("\n========== ECG MODEL RESULTS ==========")
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

train_patients = set(groups.iloc[train_idx])
test_patients = set(groups.iloc[test_idx])
print("Patient overlap:", len(train_patients.intersection(test_patients)))

joblib.dump(model, MODEL_DIR / "ecg_random_forest.joblib")

pd.DataFrame([results]).to_csv(
    RESULT_DIR / "ecg_model_results.csv",
    index=False
)

print("\nECG model saved successfully.")
