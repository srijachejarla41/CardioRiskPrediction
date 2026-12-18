from pathlib import Path
import ast

import numpy as np
import pandas as pd
import wfdb


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "ecg"
    / "ptb-xl"
    / "1.0.3"
    / "ptb-xl-1.0.3"
)

METADATA_FILE = DATASET_DIR / "ptbxl_database.csv"
STATEMENTS_FILE = DATASET_DIR / "scp_statements.csv"

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "ecg_features.csv"


def extract_features(signal):
    features = {}

    for lead in range(signal.shape[1]):
        values = signal[:, lead]

        features[f"lead_{lead}_mean"] = np.mean(values)
        features[f"lead_{lead}_std"] = np.std(values)
        features[f"lead_{lead}_min"] = np.min(values)
        features[f"lead_{lead}_max"] = np.max(values)

    return features


def main():
    print("Loading PTB-XL metadata...")

    metadata = pd.read_csv(METADATA_FILE)
    statements = pd.read_csv(STATEMENTS_FILE, index_col=0)

    diagnostic = statements[statements["diagnostic"] == 1]
    diagnostic_classes = diagnostic["diagnostic_class"].to_dict()

    rows = []

    for _, record in metadata.iterrows():

        codes = ast.literal_eval(record["scp_codes"])

        classes = {
            diagnostic_classes[code]
            for code, weight in codes.items()
            if code in diagnostic_classes and weight > 0
        }

        if classes == {"NORM"}:
            label = 0
        elif classes and "NORM" not in classes:
            label = 1
        else:
            continue

        record_path = DATASET_DIR / record["filename_lr"]

        if not Path(str(record_path) + ".hea").exists():
            continue

        if not Path(str(record_path) + ".dat").exists():
            continue

        try:
            signal, fields = wfdb.rdsamp(str(record_path))

            if signal.ndim != 2 or signal.shape[1] != 12:
                continue

            features = extract_features(signal)
            features["label"] = label

            rows.append(features)

        except Exception as error:
            print(f"Skipping ECG {record['ecg_id']}: {error}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nECG preprocessing completed.")
    print("Total processed recordings:", len(result))

    if not result.empty:
        print("\nClass distribution:")
        print(result["label"].value_counts().sort_index())

        print("\nSaved features to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()