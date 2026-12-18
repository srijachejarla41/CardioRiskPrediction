
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT_DIR / "datasets" / "processed" / "train.csv"
TEST_FILE = ROOT_DIR / "datasets" / "processed" / "test.csv"

MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "evaluation" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "target"


def load_data():
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "Processed datasets not found. "
            "Complete preprocessing first."
        )

    train_data = pd.read_csv(TRAIN_FILE)
    test_data = pd.read_csv(TEST_FILE)

    X_train = train_data.drop(columns=[TARGET_COLUMN])
    y_train = train_data[TARGET_COLUMN]

    X_test = test_data.drop(columns=[TARGET_COLUMN])
    y_test = test_data[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    matrix = confusion_matrix(y_test, predictions)

    print(f"\n========== {name} ==========")

    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    return metrics


def train_models():
    print("Loading processed datasets...")

    X_train, X_test, y_train, y_test = load_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight="balanced",
        ),
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        filename = (
            "logistic_regression.joblib"
            if name == "Logistic Regression"
            else "random_forest.joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename,
        )

        metrics = evaluate_model(
            name,
            model,
            X_test,
            y_test,
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False,
    )

    with open(
        RESULT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nModel training completed!")
    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nSaved models:")
    print(MODEL_DIR / "logistic_regression.joblib")
    print(MODEL_DIR / "random_forest.joblib")


if __name__ == "__main__":
    train_models()
