
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT_DIR / "datasets" / "clinical"

OUTPUT_FILE = OUTPUT_DIR / "heart_disease_cleveland.csv"

DATASET_URL = (
    "https://archive.ics.uci.edu/"
    "ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]


# --------------------------------------------------
# DOWNLOAD DATASET
# --------------------------------------------------

def download_dataset():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Downloading UCI Cleveland Heart Disease dataset...")

    try:

        data = pd.read_csv(
            DATASET_URL,
            names=COLUMN_NAMES,
            na_values="?",
            skipinitialspace=True,
        )

        if data.empty:
            raise ValueError("Downloaded dataset is empty.")

        # Convert original disease severity target into binary target.
        data["target"] = (
            pd.to_numeric(
                data["num"],
                errors="coerce",
            ) > 0
        ).astype(int)

        data.to_csv(
            OUTPUT_FILE,
            index=False,
        )

        print("\nDataset downloaded successfully!")

        print(f"Rows: {data.shape[0]}")
        print(f"Columns: {data.shape[1]}")

        print("\nTarget distribution:")

        print(data["target"].value_counts())

        print(f"\nSaved at: {OUTPUT_FILE}")

    except Exception as error:

        print("\nDataset download failed.")

        raise RuntimeError(
            f"Unable to download dataset: {error}"
        ) from error


if __name__ == "__main__":
    download_dataset()
