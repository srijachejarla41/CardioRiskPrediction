# EXPLAINABLE AND PRIVACY PRESERVING CARDIOVASCULAR RISK PREDICTION FROM MULTI MODEL HEALTH DATA

## 1. Project Overview

This project presents an explainable and privacy-preserving cardiovascular risk prediction system using machine learning, Explainable Artificial Intelligence (XAI), and simulated Federated Learning.

The system explores two health-data modalities:

- Clinical health data using the UCI Cleveland Heart Disease dataset.
- ECG data using the PTB-XL dataset.

Separate machine-learning pipelines are developed for clinical and ECG data. The project uses Logistic Regression and Random Forest for clinical classification and Random Forest for ECG classification. SHAP is used to explain model predictions, while Flower and Federated Averaging (FedAvg) simulate collaborative model training across multiple clients.

The application provides an interactive interface through Streamlit.

## 2. Objectives

- Develop machine-learning models for cardiovascular risk classification.
- Process clinical and ECG health data.
- Apply explainable AI techniques to improve model interpretability.
- Explore privacy-preserving training through Federated Learning.
- Provide an interactive prediction interface.
- Evaluate model performance using standard classification metrics.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Logistic Regression | Clinical classification |
| Random Forest | Clinical and ECG classification |
| SHAP | Model explainability |
| Flower | Federated Learning simulation |
| FedAvg | Federated model aggregation |
| Streamlit | Interactive frontend |
| Matplotlib | Data visualization |

## 4. Datasets

### 4.1 Clinical Dataset

Dataset: UCI Cleveland Heart Disease Dataset.

- 303 records
- 13 input features
- Original target representing disease severity
- Converted into a binary classification target

Target interpretation:
- 0: No disease indicated
- 1: Disease indicated

### 4.2 ECG Dataset

Dataset: PTB-XL ECG Dataset.

The ECG pipeline uses ECG records to extract numerical features for machine-learning classification.

The raw PTB-XL dataset is not included in this GitHub repository. Processed ECG features are available under `datasets/processed/`.

## 5. Project Modules

### Data Collection
Downloads the clinical dataset using the dataset download script.

### Data Preprocessing
- Handles missing values.
- Encodes categorical variables.
- Applies numerical scaling.
- Splits data into training and testing sets.
- Extracts numerical features from ECG records.

### Clinical Machine Learning
Two algorithms are implemented:

1. Logistic Regression
2. Random Forest

### ECG Classification
A Random Forest classifier is trained using processed ECG features.

### Explainable Artificial Intelligence
SHAP (SHapley Additive exPlanations) is used to understand feature contributions to model predictions.

### Federated Learning
Flower is used to simulate three clients.

- Each client trains a Logistic Regression model locally.
- The server aggregates model parameters.
- Federated Averaging (FedAvg) is used for aggregation.

This is a simulated federated-learning environment running on a single machine.

### Frontend
Streamlit provides an interactive interface for entering health parameters and viewing available predictions and explanations.

## 6. Model Evaluation Results

### 6.1 Clinical Model Performance

The following results are obtained from the project's evaluation files.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 88.52% | 90.16% |
| Precision | 83.87% | 84.38% |
| Recall | 92.86% | 96.43% |
| F1-score | 88.14% | 90.00% |
| ROC-AUC | 96.65% | 94.59% |

### 6.2 ECG Model Performance

ECG Random Forest evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 75.58% |
| Precision | 77.71% |
| Recall | 73.02% |
| F1-score | 75.29% |
| ROC-AUC | 83.20% |

Note: Clinical and ECG results come from separate evaluation pipelines and should not be interpreted as a direct comparison.

## 7. Federated Learning Workflow

The federated-learning module simulates three clients using separate partitions of the processed clinical training dataset.

1. The training data is divided among clients.
2. Each client performs local Logistic Regression training.
3. Model parameters are shared with the aggregation server.
4. The server applies FedAvg.
5. The aggregated model is produced.

The simulation demonstrates collaborative learning without directly centralizing client training records during the simulated training process.

## 8. Project Structure

```text
CardioRiskPrediction/
│
├── datasets/
│   ├── clinical/
│   ├── processed/
│   └── download_dataset.py
│
├── ecg/
│   ├── preprocess_ecg.py
│   └── train_ecg.py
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
│   └── federated_learning.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── model_metrics.json
│   └── results/
│
├── frontend/
│   └── app.py
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 9. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/srijachejarla41/CardioRiskPrediction.git
cd CardioRiskPrediction
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Linux or WSL:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch the Streamlit application

```bash
streamlit run frontend/app.py
```

Note: The application also requires its expected model and processed-data files. The raw PTB-XL dataset is not included in this repository. Follow the project's preprocessing and training scripts when rebuilding model artifacts.

## 10. Privacy Considerations and Limitations

Federated Learning reduces the need to centralize raw training records in the simulated workflow. However, model updates may still reveal information.

This academic prototype does not implement:

- Differential Privacy
- Secure Aggregation
- Formal privacy guarantees
- Independent hospital infrastructure

Additional limitations:

- Clinical and ECG predictions are developed using separate pipelines.
- The project has not undergone clinical validation.
- Evaluation results are based on the available dataset splits.
- The system is intended for educational and research purposes.

## 11. Intended Use

This project is an academic and educational prototype developed to demonstrate machine learning, explainable AI, ECG feature processing, and simulated federated learning.

It is not intended for medical diagnosis, treatment recommendations, or clinical decision-making.

## 12. Author

GitHub: https://github.com/srijachejarla41

Repository: https://github.com/srijachejarla41/CardioRiskPrediction

---

## Application Screenshots

### Screenshot 1
![Application Screenshot 1](screenshots/Screenshot%202026-12-18%20205328.png)

### Screenshot 2
![Application Screenshot 2](screenshots/Screenshot%202026-12-18%20205543.png)

### Screenshot 3
![Application Screenshot 3](screenshots/Screenshot%202026-12-18%20205555.png)

### Screenshot 4
![Application Screenshot 4](screenshots/Screenshot%202026-12-18%20205611.png)
