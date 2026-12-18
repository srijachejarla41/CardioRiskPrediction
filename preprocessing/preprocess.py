
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "datasets" / "clinical" / "heart_disease_cleveland.csv"
OUTPUT_DIR = ROOT_DIR / "datasets" / "processed"
MODEL_DIR = ROOT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Dataset features
NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

TARGET_COLUMN = "target"


def load_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Run the dataset download script first."
        )

    data = pd.read_csv(INPUT_FILE)

    # Create binary target if it does not already exist.
    if TARGET_COLUMN not in data.columns:
        if "num" not in data.columns:
            raise ValueError(
                "Dataset must contain either 'target' or 'num'."
            )

        data[TARGET_COLUMN] = (data["num"] > 0).astype(int)

    # Remove original target column to prevent data leakage.
    if "num" in data.columns:
        data = data.drop(columns=["num"])

    required_columns = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = data[required_columns].copy()

    # Convert all feature columns to numeric values.
    for column in NUMERICAL_FEATURES + CATEGORICAL_FEATURES:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data[TARGET_COLUMN] = pd.to_numeric(
        data[TARGET_COLUMN], errors="coerce"
    )

    data = data.dropna(subset=[TARGET_COLUMN])

    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)

    return data


def preprocess_data():
    print("Loading dataset...")

    data = load_dataset()

    X = data[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET_COLUMN]

    print(f"Dataset shape: {data.shape}")

    # Stratified split preserves class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Numerical preprocessing.
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical preprocessing.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # Combine both preprocessing pipelines.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            (
                "cat",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    print("Fitting preprocessing pipeline...")

    # Fit only on training data to prevent data leakage.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the same transformations to test data.
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    train_df = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
    )

    test_df = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
    )

    train_df[TARGET_COLUMN] = y_train.reset_index(drop=True)
    test_df[TARGET_COLUMN] = y_test.reset_index(drop=True)

    # Save processed datasets.
    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
    )

    # Save fitted preprocessing pipeline.
    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib",
    )

    print("\nPreprocessing completed successfully!")
    print(f"Training samples: {len(train_df)}")
    print(f"Testing samples: {len(test_df)}")
    print(f"Processed features: {len(feature_names)}")
    print(f"Training file: {OUTPUT_DIR / 'train.csv'}")
    print(f"Testing file: {OUTPUT_DIR / 'test.csv'}")
    print(f"Preprocessor: {MODEL_DIR / 'preprocessor.joblib'}")


if __name__ == "__main__":
    preprocess_data()
