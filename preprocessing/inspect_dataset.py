
from pathlib import Path
import pandas as pd


def inspect_dataset():
    project_root = Path(__file__).resolve().parent.parent

    dataset_path = (
        project_root
        / "datasets"
        / "clinical"
        / "heart_disease_cleveland.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    data = pd.read_csv(dataset_path)

    print("\n========== DATASET INSPECTION ==========")

    print("\n1. Dataset dimensions")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    print("\n2. Column names")
    print(data.columns.tolist())

    print("\n3. Data types")
    print(data.dtypes)

    print("\n4. Missing values")
    print(data.isnull().sum())

    print("\n5. Duplicate records")
    print(data.duplicated().sum())

    print("\n6. Target distribution")
    print(data["target"].value_counts().sort_index())

    print("\n7. Target percentages")
    print(
        (data["target"].value_counts(normalize=True)
         .sort_index() * 100).round(2)
    )

    print("\n8. Statistical summary")
    print(data.describe().round(2).to_string())

    print("\n9. First five records")
    print(data.head().to_string(index=False))

    print("\n========== INSPECTION COMPLETED ==========")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    inspect_dataset()
