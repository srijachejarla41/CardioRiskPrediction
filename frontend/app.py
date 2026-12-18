
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import wfdb


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT_DIR / "models" / "random_forest.joblib"
PREPROCESSOR_FILE = ROOT_DIR / "models" / "preprocessor.joblib"

ECG_MODEL_FILE = ROOT_DIR / "models" / "ecg_random_forest.joblib"

SHAP_FILE = (
    ROOT_DIR
    / "explainability"
    / "results"
    / "feature_importance.csv"
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cardiovascular Risk Prediction",
    page_icon="❤️",
    layout="wide",
)

st.title("❤️ Cardiovascular Risk Prediction System")

st.markdown(
    """
    ### Explainable and Privacy-Preserving Cardiovascular Risk Prediction

    This application demonstrates two separate health-data
    classification branches:

    - Clinical data-based cardiovascular disease classification.
    - ECG signal-based normal/abnormal classification.
    """
)

st.divider()


# --------------------------------------------------
# LOAD CLINICAL COMPONENTS
# --------------------------------------------------

@st.cache_resource
def load_components():

    if not MODEL_FILE.exists():
        raise FileNotFoundError("Random Forest model not found.")

    if not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError("Preprocessor not found.")

    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)

    explainer = shap.TreeExplainer(model)

    return model, preprocessor, explainer


try:
    model, preprocessor, explainer = load_components()

except Exception as error:
    st.error(f"Unable to load clinical components: {error}")
    st.stop()


# --------------------------------------------------
# CLINICAL DATA PREDICTION
# --------------------------------------------------

st.header("1. Clinical Data-Based Prediction")

st.subheader("Enter Health Parameters")

st.caption(
    "Enter values for the demonstration model. "
    "These inputs are not a substitute for clinical assessment."
)

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=45,
        )

        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male",
        )

        cp = st.selectbox(
            "Chest pain type",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Typical angina",
                2: "Atypical angina",
                3: "Non-anginal pain",
                4: "Asymptomatic",
            }[x],
        )

        trestbps = st.number_input(
            "Resting blood pressure (mm Hg)",
            min_value=50,
            max_value=250,
            value=120,
        )

    with col2:

        chol = st.number_input(
            "Serum cholesterol (mg/dl)",
            min_value=50,
            max_value=700,
            value=200,
        )

        fbs = st.selectbox(
            "Fasting blood sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
        )

        restecg = st.selectbox(
            "Resting ECG result",
            options=[0, 1, 2],
        )

        thalach = st.number_input(
            "Maximum heart rate achieved",
            min_value=40,
            max_value=250,
            value=150,
        )

    with col3:

        exang = st.selectbox(
            "Exercise-induced angina",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
        )

        oldpeak = st.number_input(
            "ST depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
        )

        slope = st.selectbox(
            "Slope of peak exercise ST segment",
            options=[1, 2, 3],
        )

        ca = st.selectbox(
            "Number of major vessels",
            options=[0, 1, 2, 3],
        )

        thal = st.selectbox(
            "Thalassemia",
            options=[3, 6, 7],
            format_func=lambda x: {
                3: "Normal",
                6: "Fixed defect",
                7: "Reversible defect",
            }[x],
        )

    submitted = st.form_submit_button(
        "Predict Cardiovascular Risk",
        use_container_width=True,
    )


# --------------------------------------------------
# CLINICAL PREDICTION RESULTS
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame(
        [[
            age,
            trestbps,
            chol,
            thalach,
            oldpeak,
            sex,
            cp,
            fbs,
            restecg,
            exang,
            slope,
            ca,
            thal,
        ]],
        columns=[
            "age",
            "trestbps",
            "chol",
            "thalach",
            "oldpeak",
            "sex",
            "cp",
            "fbs",
            "restecg",
            "exang",
            "slope",
            "ca",
            "thal",
        ],
    )

    st.divider()
    st.subheader("Clinical Prediction Results")

    try:

        processed_data = preprocessor.transform(input_data)

        prediction = int(model.predict(processed_data)[0])

        probability = float(
            model.predict_proba(processed_data)[0][1]
        )

        left, right = st.columns(2)

        with left:

            if prediction == 1:
                st.warning(
                    "Model classification: "
                    "Cardiovascular disease indicated"
                )
            else:
                st.success(
                    "Model classification: "
                    "No cardiovascular disease indicated"
                )

        with right:

            st.metric(
                "Model-estimated positive-class probability",
                f"{probability * 100:.2f}%",
            )

        st.caption(
            "This probability is the model's output for this input. "
            "It is not a clinically validated estimate of personal risk."
        )

        # SHAP EXPLANATION

        st.divider()
        st.subheader("Explainable AI - SHAP Analysis")

        feature_names = preprocessor.get_feature_names_out()

        transformed_df = pd.DataFrame(
            processed_data,
            columns=feature_names,
        )

        shap_values = explainer.shap_values(transformed_df)

        if isinstance(shap_values, list):
            positive_shap_values = shap_values[1]

        elif (
            isinstance(shap_values, np.ndarray)
            and shap_values.ndim == 3
        ):
            positive_shap_values = shap_values[:, :, 1]

        else:
            positive_shap_values = shap_values

        positive_shap_values = np.asarray(
            positive_shap_values
        )

        if positive_shap_values.ndim != 2:
            raise ValueError("Unexpected SHAP output dimensions.")

        contributions = pd.DataFrame({
            "Feature": feature_names,
            "SHAP contribution": positive_shap_values[0],
        })

        contributions["Absolute contribution"] = (
            contributions["SHAP contribution"].abs()
        )

        contributions = contributions.sort_values(
            "Absolute contribution",
            ascending=False,
        )

        st.write(
            "The following features have the largest "
            "contributions to the model output."
        )

        st.dataframe(
            contributions.drop(
                columns=["Absolute contribution"]
            ),
            use_container_width=True,
            hide_index=True,
        )

        if SHAP_FILE.exists():

            importance_df = pd.read_csv(SHAP_FILE)

            st.divider()
            st.subheader("Overall SHAP Feature Importance")

            st.bar_chart(
                importance_df.head(10).set_index("feature")[
                    "mean_absolute_shap_value"
                ]
            )

        else:

            st.info(
                "Run the SHAP explainability module "
                "to generate overall feature importance."
            )

    except Exception as error:

        st.error(f"Prediction or explanation failed: {error}")


# --------------------------------------------------
# ECG FEATURE EXTRACTION
# --------------------------------------------------

def extract_ecg_features(signal):

    features = {}

    for lead in range(signal.shape[1]):

        values = signal[:, lead]

        features[f"lead_{lead}_mean"] = np.mean(values)
        features[f"lead_{lead}_std"] = np.std(values)
        features[f"lead_{lead}_min"] = np.min(values)
        features[f"lead_{lead}_max"] = np.max(values)

    return features


# --------------------------------------------------
# LOAD ECG MODEL
# --------------------------------------------------

@st.cache_resource
def load_ecg_model():

    if not ECG_MODEL_FILE.exists():
        raise FileNotFoundError("ECG model not found.")

    return joblib.load(ECG_MODEL_FILE)


# --------------------------------------------------
# ECG CLASSIFICATION
# --------------------------------------------------

st.divider()

st.header("2. ECG Signal-Based Classification")

st.markdown(
    """
    Upload a compatible PTB-XL-style ECG recording.

    The ECG model analyses 12-lead signal statistics and
    classifies the recording as Normal or Abnormal.
    """
)

st.caption(
    "Required: matching .hea and .dat files from a "
    "12-lead, 100 Hz, 10-second ECG recording."
)

uploaded_files = st.file_uploader(
    "Upload ECG files (.hea and .dat)",
    type=["hea", "dat"],
    accept_multiple_files=True,
)

if uploaded_files:

    headers = [
        file for file in uploaded_files
        if file.name.lower().endswith(".hea")
    ]

    data_files = [
        file for file in uploaded_files
        if file.name.lower().endswith(".dat")
    ]

    if len(headers) != 1 or len(data_files) != 1:

        st.error(
            "Please upload exactly one matching .hea file "
            "and one .dat file."
        )

    elif Path(headers[0].name).stem != Path(data_files[0].name).stem:

        st.error(
            "The .hea and .dat filenames must have the same base name."
        )

    else:

        if st.button(
            "Classify ECG Recording",
            use_container_width=True,
        ):

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    header_path = (
                        Path(temp_dir) / Path(headers[0].name).name
                    )

                    data_path = (
                        Path(temp_dir) / Path(data_files[0].name).name
                    )

                    header_path.write_bytes(headers[0].getvalue())
                    data_path.write_bytes(data_files[0].getvalue())

                    record_path = header_path.with_suffix("")

                    signal, fields = wfdb.rdsamp(str(record_path))

                # Validate signal format

                if signal.ndim != 2 or signal.shape[1] != 12:

                    raise ValueError(
                        "The ECG must contain exactly 12 leads."
                    )

                if fields.get("fs") != 100:

                    raise ValueError(
                        "The ECG sampling frequency must be 100 Hz."
                    )

                if signal.shape[0] != 1000:

                    raise ValueError(
                        "The ECG recording must contain 1000 samples "
                        "(10 seconds at 100 Hz)."
                    )

                if not np.isfinite(signal).all():

                    raise ValueError(
                        "The ECG signal contains invalid numerical values."
                    )

                # Extract features

                feature_dict = extract_ecg_features(signal)

                feature_data = pd.DataFrame([feature_dict])

                # Load model and preserve training feature order

                ecg_model = load_ecg_model()

                expected_features = list(
                    ecg_model.feature_names_in_
                )

                feature_data = feature_data.reindex(
                    columns=expected_features
                )

                if feature_data.isnull().any().any():

                    raise ValueError(
                        "ECG feature columns do not match the trained model."
                    )

                # Predict

                prediction = int(
                    ecg_model.predict(feature_data)[0]
                )

                probabilities = ecg_model.predict_proba(
                    feature_data
                )[0]

                abnormal_probability = float(
                    probabilities[
                        list(ecg_model.classes_).index(1)
                    ]
                )

                st.divider()
                st.subheader("ECG Classification Results")

                left, right = st.columns(2)

                with left:

                    if prediction == 0:

                        st.success(
                            "ECG Model Classification: Normal"
                        )

                    else:

                        st.warning(
                            "ECG Model Classification: Abnormal"
                        )

                with right:

                    st.metric(
                        "Model-estimated abnormal-class probability",
                        f"{abnormal_probability * 100:.2f}%",
                    )

                st.caption(
                    "This is an experimental model output based on "
                    "PTB-XL diagnostic labels. It is not a clinical "
                    "diagnosis or a prediction of future heart attacks."
                )

            except Exception as error:

                st.error(f"ECG classification failed: {error}")


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("About This Project")

st.markdown(
    """
    - **Clinical Machine Learning:** Logistic Regression and Random Forest.
    - **ECG Classification:** Random Forest using PTB-XL ECG recordings.
    - **Explainable AI:** SHAP.
    - **Federated Learning:** Flower with three simulated clients.
    - **Clinical Dataset:** UCI Cleveland Heart Disease dataset.
    - **ECG Dataset:** PTB-XL.
    """
)

st.info(
    "Research and educational prototype only. "
    "The two datasets are processed through separate branches. "
    "This application is not a medical diagnostic tool. "
    "Do not use its predictions to make healthcare decisions."
)
