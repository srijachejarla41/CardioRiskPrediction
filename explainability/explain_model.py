
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT_DIR / "models" / "random_forest.joblib"
TEST_FILE = ROOT_DIR / "datasets" / "processed" / "test.csv"

OUTPUT_DIR = ROOT_DIR / "explainability" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "target"


def explain_model():
    print("========== SHAP EXPLAINABILITY ==========")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Random Forest model not found. Train the model first."
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            "Test dataset not found. Run preprocessing first."
        )

    print("Loading Random Forest model...")

    model = joblib.load(MODEL_FILE)

    test_data = pd.read_csv(TEST_FILE)

    X_test = test_data.drop(columns=[TARGET_COLUMN])

    # Limit samples to keep explanation computation manageable.
    X_explain = X_test.copy()

    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_explain)

    # For binary classification, select the positive class.
    if isinstance(shap_values, list):
        positive_shap_values = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        positive_shap_values = shap_values[:, :, 1]
    else:
        positive_shap_values = shap_values

    positive_shap_values = np.asarray(positive_shap_values)

    if positive_shap_values.ndim != 2:
        raise ValueError(
            "Unexpected SHAP output shape: "
            f"{positive_shap_values.shape}"
        )

    if positive_shap_values.shape != X_explain.shape:
        raise ValueError(
            "SHAP values and input features have incompatible shapes."
        )

    # Calculate mean absolute SHAP importance.
    importance_values = np.abs(
        positive_shap_values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": X_explain.columns,
        "mean_absolute_shap_value": importance_values,
    })

    importance_df = importance_df.sort_values(
        by="mean_absolute_shap_value",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    print("\nTop 10 influential features:")

    print(
        importance_df.head(10).to_string(index=False)
    )

    # SHAP summary plot.
    print("\nGenerating SHAP summary plot...")

    shap.summary_plot(
        positive_shap_values,
        X_explain,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # SHAP feature importance bar plot.
    print("Generating SHAP importance plot...")

    shap.summary_plot(
        positive_shap_values,
        X_explain,
        plot_type="bar",
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Individual explanation.
    print("Generating individual explanation...")

    sample_index = 0

    explanation = shap.Explanation(
        values=positive_shap_values[sample_index],
        base_values=np.asarray(
            explainer.expected_value
        ).reshape(-1)[-1],
        data=X_explain.iloc[sample_index].values,
        feature_names=X_explain.columns.tolist(),
    )

    shap.plots.waterfall(
        explanation,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_waterfall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Save individual SHAP contributions.
    individual_df = pd.DataFrame({
        "feature": X_explain.columns,
        "feature_value": X_explain.iloc[sample_index].values,
        "shap_value": positive_shap_values[sample_index],
    })

    individual_df["absolute_shap_value"] = (
        individual_df["shap_value"].abs()
    )

    individual_df = individual_df.sort_values(
        by="absolute_shap_value",
        ascending=False,
    )

    individual_df.to_csv(
        OUTPUT_DIR / "individual_explanation.csv",
        index=False,
    )

    print("\nSHAP explainability completed successfully!")

    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    explain_model()
