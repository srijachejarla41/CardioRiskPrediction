
# Explainable and Privacy-Preserving Cardiovascular Risk Prediction

## 1. Project Overview

This project demonstrates cardiovascular disease classification
using machine learning, explainable AI, and simulated federated learning.

The system uses the UCI Cleveland Heart Disease dataset.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- Logistic Regression
- SHAP
- Flower
- Streamlit
- Matplotlib

## 3. Project Modules

### Data Collection
Downloads the UCI Cleveland Heart Disease dataset.

### Data Preprocessing
- Handles missing values.
- Applies numerical scaling.
- Encodes categorical variables.
- Splits the dataset into training and testing sets.

### Machine Learning
Two classification algorithms are implemented:

1. Logistic Regression
2. Random Forest

### Explainable AI
SHAP explains the contribution of input features
to the model predictions.

### Federated Learning
Flower simulates three clients.

Each client trains a Logistic Regression model locally.
The server aggregates the model parameters using
Federated Averaging (FedAvg).

### Frontend
Streamlit provides an interactive interface for
entering health parameters and viewing predictions
and explanations.

## 4. Dataset

Dataset: UCI Heart Disease - Cleveland

Original dataset characteristics:
- 303 records
- 13 input features
- Original disease severity target

The original target is converted into a binary classification target:

- 0: No disease indicated
- 1: Disease indicated

## 5. Project Structure

```text
CardioRiskPrediction/
│
├── datasets/
│   ├── clinical/
│   ├── processed/
│   └── download_dataset.py
│
├── preprocessing/
│   └── preprocess.py
│
├── training/
│   └── train_models.py
│
├── models/
│
├── explainability/
│   ├── explain_model.py
│   └── results/
│
├── privacy/
│   ├── __init__.py
│   └── federated_learning.py
│
├── evaluation/
│   ├── evaluate.py
│   └── results/
│
├── frontend/
│   └── app.py
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 6. Machine Learning Workflow

1. Download the dataset.
2. Preprocess the data.
3. Train classification models.
4. Evaluate model performance.
5. Generate SHAP explanations.
6. Run the federated-learning simulation.
7. Launch the Streamlit frontend.

## 7. Federated Learning Workflow

Three simulated clients receive separate partitions
of the processed training dataset.

Each client performs local Logistic Regression training.

The server aggregates their model parameters using FedAvg.

This is a single-machine simulation, not an implementation
across independent hospitals.

## 8. Privacy Limitations

Federated learning reduces the need to centralize
raw training records in the simulated workflow.

However, model updates can still expose information.

This prototype does not implement:
- Differential privacy
- Secure aggregation
- Formal privacy guarantees
- Independent hospital infrastructure

## 9. Important Limitations

- The dataset contains tabular clinical data only.
- ECG data is not integrated.
- Multimodal data integration is future work.
- Only a small held-out test set is used.
- The model has not undergone clinical validation.

## 10. Intended Use

This project is an academic and educational prototype.

It is not intended for medical diagnosis or
clinical decision-making.
