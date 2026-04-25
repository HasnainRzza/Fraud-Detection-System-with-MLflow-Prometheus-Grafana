# 🛡️ Fraud Detection MLOps Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange?logo=mlflow)
![Prometheus](https://img.shields.io/badge/Prometheus-Monitoring-red?logo=prometheus)
![Grafana](https://img.shields.io/badge/Grafana-Dashboards-yellow?logo=grafana)
![CI](https://img.shields.io/badge/GitHub_Actions-CI-black?logo=github)

**A production-grade MLOps pipeline for real-time financial fraud detection — from raw data to live inference with full observability.**

</div>

---

## 📖 What is This?

This project is a complete, end-to-end **Machine Learning Operations (MLOps)** system for detecting fraudulent financial transactions. It is designed to be fully automated, it trains models, monitors their performance over time, detects when incoming data starts to look different from training data (**data drift**), and automatically retrains models to adapt.

**You do NOT need to be a data scientist to run this.** This README will walk you through every step from installing dependencies to viewing live dashboards in your browser.

---

## System Architecture

```
📂 fraud_detection/
│
├── 📁 data/
│   ├── raw/                    # Raw IEEE fraud dataset (CSV files)
│   └── preprocessed/           # Processed, model-ready data
│
├── 📁 src/
│   ├── ingestion/              # Loads raw CSV files & environment paths
│   ├── preprocessing/          # Cleans data — fills missing values, encodes features
│   ├── feature_engineering/    # Creates new analytical features
│   ├── imbalance/              # Handles fraud class imbalance (SMOTE, undersampling, class weights)
│   ├── train/                  # Trains LightGBM, XGBoost, and Hybrid RF models
│   ├── evaluation/             # Calculates precision, recall, AUC and logs to MLflow
│   ├── monitoring/             # Drift detection & Prometheus metrics
│   ├── validation/             # Schema validation for incoming data
│   ├── retraining/             # Automatically retrains model when drift is detected
│   └── deployment/             # Saves & loads models to/from disk
│
├── 📁 monitoring/
│   ├── prometheus.yml          # Prometheus scrape configuration
│   └── alert_rules.yml         # Alert thresholds (recall drop, drift, latency)
│
├── 📁 tests/                   # Unit tests (run automatically via CI)
├── 📁 .github/workflows/       # GitHub Actions CI pipeline
│
├── api.py                      # 🚀 FastAPI inference & control server
├── main.py                     # Full training pipeline runner
├── simulate_drift.py           # Tool to manually simulate data drift
└── requirements.txt            # All Python dependencies
```

---

## Models & Performance

Five different model strategies were trained and evaluated on the **IEEE-CIS Fraud Detection** dataset (~590,000 transactions, with ~3.5% fraud rate).

### Model Comparison Table

| Model | Strategy | Precision | Recall | F1 Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| LightGBM | SMOTE | 0.860 | 0.708 | 0.777 | 0.966 |
| LightGBM | Undersampling | 0.505 | **0.899** | 0.646 | 0.969 |
| LightGBM | Class Weight | 0.553 | 0.889 | 0.682 | 0.971 |
| LightGBM (Cost-Sensitive) | Class Weight | 0.583 | 0.883 | 0.702 | 0.972 |
| **XGBoost** | Class Weight | 0.672 | 0.886 | **0.765** | **0.976** |
| **Hybrid RF** | Class Weight | **0.944** | 0.696 | **0.801** | 0.969 |

> **How to read this table:**
> - **Precision** — Of all transactions the model flagged as fraud, how many actually were? *(Higher = fewer false alarms)*
> - **Recall** — Of all actual fraud cases, how many did the model catch? *(Higher = fewer missed frauds)* — **Critical for fraud!**
> - **F1 Score** — Balanced score combining both Precision and Recall.
> - **AUC** — Overall ranking ability of the model. Closer to 1.0 is better.

### Business Cost Analysis

Missing a fraudulent transaction is far more expensive than a false alarm. Using a business cost model:

| Strategy | Business Cost (USD) |
|----------|-------------------|
| SMOTE | $333,110 |
| Undersampling | **$134,470**  |
| Class Weight | $141,770 |

> **Recommendation:** For minimising financial losses, **Undersampling** yields the lowest business cost — it catches more fraud (high recall) even at the cost of some false positives.

---

## Quick Start (For Beginners)

### Step 1: Prerequisites

Before you start, make sure you have:
- **Python 3.10 or higher** installed ([Download here](https://www.python.org/downloads/))
- **Git** installed ([Download here](https://git-scm.com/))

### Step 2: Clone the Project

```bash
git clone https://github.com/YOUR_USERNAME/fraud_detection.git
cd fraud_detection
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs everything the project needs — FastAPI, LightGBM, XGBoost, MLflow, Prometheus client, and more.

### Step 4: Add Your Data

Place the IEEE-CIS Fraud Detection CSV files inside:
```
data/raw/ieee-fraud-detection/
├── train_identity.csv
├── train_transaction.csv
├── test_identity.csv
└── test_transaction.csv
```

> Dataset available on [Kaggle - IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data)

### Step 5: Start the API

```bash
uvicorn api:app --reload
```

Open your browser and go to  **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

You will see the interactive interface — no coding required to use it!

---

## API Endpoints

Once the API is running, you can interact with these three main actions:

### 1. `POST /train` — Train a Model

Trains a new fraud detection model with your specified strategy and algorithm.

**Example payload:**
```json
{
  "strategy": "cw",
  "model": "lgbm"
}
```

**Available strategies:**
| Code | Strategy | Description |
|------|----------|-------------|
| `cw` | Class Weight | Penalises misclassifying fraud more heavily |
| `sm` | SMOTE | Synthetically generates more fraud examples |
| `us` | Undersampling | Reduces the majority (non-fraud) class |

**Available models:**
| Code | Model |
|------|-------|
| `lgbm` | LightGBM |
| `xgb` | XGBoost |
| `cel` | Cost-Sensitive LightGBM |
| `hrf` | Hybrid Random Forest |

---

### 2. `GET /sample-payload` — Get a Test Input

Returns a ready-to-use JSON payload for testing. Copy the output and paste it into `/predict`.

---

### 3. `POST /predict` — Make a Fraud Prediction

Takes a transaction's feature values (copied from `/sample-payload`) and returns:
- **Prediction** — `0` means Not Fraud, `1` means Fraud
- **Probabilities** — confidence score from `0.0` to `1.0`

---

### 4. `POST /simulate-drift` — Simulate Data Drift

Triggers the full drift detection pipeline. If the incoming data distribution has shifted enough, the model **automatically retrains itself** and saves the new version!

---

## Monitoring with Prometheus & Grafana

The system exposes live metrics for real-time monitoring.

### Start Prometheus

```bash
# Navigate to your Prometheus installation folder first
.\prometheus.exe --config.file="monitoring/prometheus.yml"
```

Prometheus will start scraping metrics from your FastAPI server every 5 seconds.

### Configure Grafana

1. Open Grafana at [http://localhost:3000](http://localhost:3000)
2. Go to **Connections** → **Add new connection** → **Prometheus**
3. Set URL to `http://localhost:9090` → **Save & Test**

### Useful PromQL Queries for Dashboard Panels

| Dashboard | Panel Name | PromQL Query |
|-----------|------------|--------------|
| System Health | API Request Rate | `rate(http_requests_total[1m])` |
| System Health | Average Latency | `rate(http_request_duration_seconds_sum[1m]) / rate(http_request_duration_seconds_count[1m])` |
| System Health | Error Rate (5xx) | `rate(http_requests_total{status=~"5.."}[1m])` |
| Model Performance | Fraud Recall | `model_fraud_recall` |
| Model Performance | Precision | `model_fraud_precision` |
| Model Performance | False Positive Rate | `model_false_positive_rate` |
| Data Drift | Drift Ratio | `data_feature_drift_ratio` |
| Data Drift | Missing Values | `data_missing_value_ratio` |
| Model Performance | Prediction Confidence | `rate(model_prediction_confidence_bucket[5m])` |

### Prometheus Alert Rules

The system will automatically raise alerts when:

| Alert | Condition | Severity |
|-------|-----------|----------|
|  High Latency | Average response time > 2 seconds | Critical |
|  Model Degradation | Recall drops below 75% | Critical |
|  Data Drift | More than 20% of features drifted | Warning |

---

## Automated Retraining (Data Drift)

The pipeline continuously monitors whether incoming data is **statistically different** from the training data using the **Kolmogorov-Smirnov test**.

**How it works:**

```
Incoming Data → Schema Validation → Drift Detection (KS Test)
                                          |
                        Is drift > 20% of features?
                        /                          \
                      YES                           NO
                       |                             |
          Trigger Automatic Retraining          Skip — model is fine
                       |
          Evaluate New Model → Log to MLflow → Save new active_model.pkl
```

You can trigger this manually via the **`POST /simulate-drift`** endpoint or by running:

```bash
python run_drift_check.py
```

---

## Data Validation

Before any data reaches the model, it is validated for:

1. **Schema Check** — Does the data have the right columns?
2. **Type Check** — Are numeric columns actually numeric?
3. **Missing Values** — Is the missing data ratio below the acceptable threshold?

If validation fails, the pipeline halts and logs a detailed error — **no corrupt data will ever reach your model.**

---

## Experiment Tracking with MLflow

Every training run is automatically logged to MLflow including: parameters, metrics (precision, recall, F1, AUC), and model tags.

### Start the MLflow UI

```bash
mlflow ui
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to see all your experiments!

---

## Task 9: Model Explainability

Understanding **why** the model flags a transaction as fraud is critical for:
- Regulatory compliance
- Investigating false positives
- Building trust with stakeholders

### Feature Importance

LightGBM and XGBoost natively expose **feature importance** scores, ranking which transaction attributes contribute most to the fraud decision (e.g., `TransactionAmt`, `card1`, `addr1`, browser/device fingerprint features).

### SHAP Values (Why is this transaction flagged as fraud?)

SHAP (SHapley Additive exPlanations) breaks down **each individual prediction** into a contribution from each feature. A SHAP plot will show you:

> *"This transaction was flagged as fraud primarily because the `TransactionAmt` was unusually high (+0.45), the `card1` is associated with previous fraud (+0.30), and the transaction occurred at an unusual time (+0.15)."*

To generate SHAP explanations, install the library and run:

```bash
pip install shap
```

```python
import shap
import joblib
import pandas as pd

model = joblib.load("models/active_model.pkl")
X_test = pd.read_csv("data/preprocessed/processed_test.csv").drop(columns=["isFraud", "TransactionID"])

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test.head(100))

shap.summary_plot(shap_values, X_test.head(100))
```

---

## Running Unit Tests

```bash
python -m pytest tests/ -v
```

The test suite validates:
- Environment configuration and portable data paths
- API endpoint responsiveness (`/`, `/sample-payload`)

Tests are also automatically executed via **GitHub Actions CI** on every code push and pull request.

---

## CI/CD Pipeline (GitHub Actions)

Every time code is pushed to `main` or a pull request is opened, GitHub automatically:

1. Spins up an Ubuntu Linux server
2. Installs all Python dependencies
3. Runs the full `pytest` test suite
4. Reports pass/fail — preventing broken code from merging!

See the workflow definition at `.github/workflows/ci.yml`.

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `api.py` | Main FastAPI server — start this to use the system |
| `main.py` | Runs the full training pipeline end-to-end |
| `simulate_drift.py` | Artificially generates a drifted dataset for testing |
| `run_drift_check.py` | Runs the drift check + triggers retraining if needed |
| `simulate_invalid_data.py` | Creates invalid schema data to test validation |
| `monitoring/prometheus.yml` | Prometheus scrape config — point this to your Prometheus install |
| `monitoring/alert_rules.yml` | Alert thresholds for recall drops, drift, and high latency |
| `.env` | Data path configuration — uses relative paths (portable!) |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `POST /predict` returns 400 | Use `GET /sample-payload` first to get the correct feature format |
| `FileNotFoundError` on data paths | Check your `.env` file — paths should be relative like `data/raw/...` |
| MLflow not logging | Start MLflow first: `mlflow ui` before starting the API |
| Prometheus not scraping | Ensure FastAPI is running and check `http://localhost:8000/metrics` in browser |
| Model not found | Run `POST /train` first to generate `models/active_model.pkl` |

---

## Dependencies Summary

| Package | Purpose |
|---------|---------|
| `fastapi` + `uvicorn` | REST API server |
| `lightgbm`, `xgboost` | ML model libraries |
| `scikit-learn` | SMOTE, evaluation metrics |
| `mlflow` | Experiment tracking |
| `prometheus-client` | Exposes metrics to Prometheus |
| `prometheus-fastapi-instrumentator` | Auto-instruments API latency & throughput |
| `scipy` | KS-test for drift detection |
| `joblib` | Model serialisation |
| `pytest`, `httpx` | Unit testing |

---

## License

This project was built as part of an MLOps Practice. All model benchmarks are on the **IEEE-CIS Fraud Detection** dataset.
