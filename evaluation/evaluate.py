
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_FILE = ROOT_DIR / "datasets" / "processed" / "test.csv"

MODEL_DIR = ROOT_DIR / "models"

RESULT_DIR = ROOT_DIR / "evaluation" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "target"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_test_data():

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            "Test dataset not found. Run preprocessing first."
        )

    test_data = pd.read_csv(TEST_FILE)

    X_test = test_data.drop(columns=[TARGET_COLUMN])
    y_test = test_data[TARGET_COLUMN]

    return X_test, y_test


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model_name, model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        ),
    }

    print(f"\n========== {model_name} ==========")

    for metric, value in metrics.items():

        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # Confusion matrix.
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Disease",
            "Disease",
        ],
    )

    display.plot()

    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        RESULT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return metrics, predictions, probabilities


# --------------------------------------------------
# ROC CURVE
# --------------------------------------------------

def generate_roc_curve(models, X_test, y_test):

    plt.figure(figsize=(8, 6))

    for model_name, model in models.items():

        RocCurveDisplay.from_estimator(
            model,
            X_test,
            y_test,
            name=model_name,
            ax=plt.gca(),
        )

    plt.title("ROC Curve Comparison")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "roc_curve_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

def generate_comparison_chart(results_df):

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
    ]

    chart_data = results_df.set_index("Model")[
        metric_columns
    ]

    chart_data.plot(
        kind="bar",
        figsize=(10, 6),
    )

    plt.title("Machine Learning Model Comparison")

    plt.ylabel("Score")

    plt.ylim(0, 1.05)

    plt.xticks(rotation=0)

    plt.legend(
        loc="lower right"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("========== MODEL EVALUATION ==========")

    X_test, y_test = load_test_data()

    models = {
        "Logistic Regression": MODEL_DIR
        / "logistic_regression.joblib",

        "Random Forest": MODEL_DIR
        / "random_forest.joblib",
    }

    loaded_models = {}

    results = []

    for model_name, model_path in models.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        print(f"\nLoading {model_name}...")

        model = joblib.load(model_path)

        loaded_models[model_name] = model

        metrics, _, _ = evaluate_model(
            model_name,
            model,
            X_test,
            y_test,
        )

        results.append(metrics)

    # Save metrics.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "final_evaluation.csv",
        index=False,
    )

    # Generate ROC curve.
    generate_roc_curve(
        loaded_models,
        X_test,
        y_test,
    )

    # Generate comparison chart.
    generate_comparison_chart(results_df)

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    print("\nEvaluation completed successfully!")

    print(f"Results saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
