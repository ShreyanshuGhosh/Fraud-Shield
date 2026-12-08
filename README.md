# ML Serving for Fraud Detection

An end-to-end MLOps project for real-time credit card fraud detection. Covers the full pipeline from data preprocessing to model deployment on Kubernetes with automated CI/CD.

---

## Overview

This project trains a machine learning model to detect fraudulent credit card transactions and serves it as a production-ready REST API. The entire pipeline is automated using DVC, containerized with Docker, deployed on Kubernetes, and integrated with a CI/CD pipeline via GitHub Actions.

---

## Architecture

```
Raw Data (Kaggle)
      |
      v
DVC Pipeline
  1_preprocess.py  ->  2_train.py  ->  3_evaluate.py
      |
      v
Trained Models (XGBoost + RandomForest)
      |
      v
FastAPI REST API  (/predict, /health)
      |
      v
Docker Image  ->  Docker Hub
      |
      v
Kubernetes Cluster (Minikube)
  - Deployment (2 replicas)
  - Service (NodePort)
  - HPA (auto-scales 2 to 10 pods)
      |
      v
GitHub Actions CI/CD
  - Run tests
  - Build Docker image
  - Push to Docker Hub
```

---

## Tech Stack

| Category | Tool |
|----------|------|
| Language | Python 3.10 |
| ML Models | XGBoost, Random Forest |
| Pipeline | DVC |
| API | FastAPI |
| Containerization | Docker |
| Orchestration | Kubernetes (Minikube) |
| CI/CD | GitHub Actions |
| Data Versioning | DVC |
| Class Imbalance | Class weights (SMOTENC optional) |

---

## Project Structure

```
ML-Serving-for-fraude-detetction/
|
|-- data/
|   |-- FraudTrain.csv          (not tracked by git - see below)
|   |-- FraudTest.csv           (not tracked by git - see below)
|
|-- fraudshield/
|   |-- features.py             (feature engineering shared by pipeline and API)
|   |-- modeling.py             (threshold selection, class weights)
|
|-- dvc-pipeline2/
|   |-- src/
|   |   |-- 1_preprocess.py     (card history features, encoder fitted on train)
|   |   |-- 2_train.py          (class weights, validation threshold, RF + XGBoost)
|   |   |-- 3_evaluate.py       (ROC-AUC / PR-AUC on probabilities, metrics)
|   |-- dvc.yaml                (pipeline definition)
|   |-- params.yaml             (all configurable parameters)
|
|-- k8s/
|   |-- deployment.yaml         (2 replicas, liveness + readiness probes)
|   |-- service.yaml            (NodePort service)
|   |-- hpa.yaml                (auto-scales 2-10 pods based on CPU)
|
|-- .github/
|   |-- workflows/
|       |-- ci.yml              (test, build, push on every git push)
|
|-- notebook/
|   |-- main.ipynb              (original exploration notebook)
|
|-- models/                     (created by DVC pipeline)
|   |-- xgboost.pkl
|   |-- random_forest.pkl
|   |-- encoder.pkl             (categorical encoder, fitted on train only)
|   |-- metadata.json           (feature order + decision thresholds)
|
|-- metrics/                    (created by DVC pipeline)
|   |-- scores.json
|
|-- tests/                      (pytest: features + API)
|-- static/index.html           (web UI)
|-- fast_api.py                 (FastAPI application)
|-- Dockerfile
|-- requirements.txt
|-- .gitignore
```

---

## Dataset

Download from Kaggle:
https://www.kaggle.com/datasets/kartik2112/fraud-detection

Place both files in the `data/` folder:
```
data/FraudTrain.csv
data/FraudTest.csv
```

The dataset contains real credit card transactions labeled as fraud or legitimate. It has a heavy class imbalance (fraud is less than 1% of transactions), handled with class weights (`scale_pos_weight` for XGBoost, `class_weight` for Random Forest). SMOTENC can be switched on in `params.yaml`; plain SMOTE is not used because it would interpolate label-encoded categories into codes that mean nothing.

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/ShreyanshuGhosh/ML-Serving-for-fraude-detetction.git
cd ML-Serving-for-fraude-detetction
```

### 2. Install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
pip install dvc
```

### 3. Download the dataset

Download from the Kaggle link above and place in `data/`.

### 4. Run the DVC pipeline

```bash
cd dvc-pipeline2
python -m dvc repro
```

This runs all 3 stages in order:
- Preprocessing: per-card history features, age at transaction time, haversine distance in km, categorical encoder fitted on train only (unseen values map to -1)
- Training: holds out the most recent 20% of training data to choose each model's decision threshold, then refits on all training data
- Evaluation: ROC-AUC and PR-AUC from probabilities, precision/recall/F1 at the chosen threshold, saved to metrics/scores.json

### 5. View metrics

```bash
python -m dvc metrics show
```

### 6. Run the API locally

```bash
cd ..
python -m uvicorn fast_api:app --reload --port 8000
```

Web UI: http://localhost:8000 — API docs: http://localhost:8000/docs

### 7. Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| / | GET | Web UI |
| /health | GET | Health check |
| /predict | POST | Predict fraud for a transaction |

### Sample Request

The request carries the raw transaction plus aggregates of the card's earlier
transactions. The API is stateless, so the caller (or a feature store) supplies
those aggregates. Use `null` for `seconds_since_last_txn` and `card_mean_amt`
when the card has no earlier transaction.

```json
POST /predict

{
  "trans_date_trans_time": "2020-06-21 12:14:25",
  "merchant": "fraud_Kirlin and Sons",
  "category": "personal_care",
  "amt": 2.86,
  "gender": "M",
  "city": "Columbia",
  "state": "SC",
  "zip": 29209,
  "lat": 33.9659,
  "long": -80.9355,
  "city_pop": 333497,
  "job": "Mechanical engineer",
  "dob": "1968-03-19",
  "merch_lat": 33.986391,
  "merch_long": -81.200714,
  "seconds_since_last_txn": 86400,
  "txn_count_1h": 0,
  "txn_count_24h": 1,
  "card_mean_amt": 45.10,
  "merchant_seen_before": true
}
```

### Sample Response

```json
{
  "prediction": 0,
  "label": "LEGIT",
  "fraud_probability": 0.0231,
  "legit_probability": 0.9769,
  "threshold": 0.9327
}
```

---

## Docker

```bash
# Build
docker build -t shreyanshughosh/fraud-detector:latest .

# Run
docker run -p 8000:8000 shreyanshughosh/fraud-detector:latest

# Pull from Docker Hub
docker pull shreyanshughosh/fraud-detector:latest
```

---

## Kubernetes Deployment

Requirements: Minikube and kubectl installed.

```bash
# Start cluster
minikube start

# Deploy
kubectl apply -f k8s/

# Check pods
kubectl get pods

# Get API URL
minikube service fraud-api-service --url

# Check autoscaler
kubectl get hpa
```

The HPA automatically scales pods between 2 and 10 based on CPU usage. If CPU exceeds 70%, new pods are added automatically.

---

## CI/CD Pipeline

Every push to the `main` branch automatically:

1. Sets up Python environment
2. Installs dependencies
3. Runs the test suite (a failing test fails the pipeline)
4. Builds Docker image (pushes to `main` only, not pull requests)
5. Pushes to Docker Hub with `latest` tag and commit SHA tag

The image copies `models/` from the build context. The models are tracked by
DVC, not git, so CI needs a configured DVC remote and a `dvc pull` step before
the build; without one the image has no model files and the API will not start.

Pipeline defined in `.github/workflows/ci.yml`.

Required GitHub Secrets:
- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

---

## Model Performance

Test set: `FraudTest.csv` (555,719 transactions, 2,145 fraud), which comes after
the training period. Thresholds are chosen on the most recent 20% of the
training data, never on the test set. AUCs are computed from probabilities.

| Metric | Random Forest | XGBoost |
|--------|--------------|---------|
| Precision (Fraud) | 0.85 | 0.86 |
| Recall (Fraud) | 0.79 | 0.81 |
| F1 Score (Fraud) | 0.82 | 0.84 |
| ROC AUC | 0.990 | 0.997 |
| PR AUC | 0.864 | 0.899 |
| Threshold (from validation) | 0.44 | 0.93 |

The API serves XGBoost. PR AUC is the more telling number here: with 0.4% fraud,
ROC AUC stays high even for weak models.

Previous version, for comparison: XGBoost precision 0.06 / recall 0.93 / F1 0.10
at a fixed 0.3 threshold; Random Forest ROC AUC was reported as 0.84 because it
was computed on 0/1 predictions (0.96 from probabilities).

--------|--------------|---------|
| Precision (Fraud) | 0.59 | 0.06 |
| Recall (Fraud) | 0.69 | 0.93 |
| F1 Score (Fraud) | 0.64 | 0.10 |
| ROC AUC | 0.84 | 0.98 |

XGBoost achieves higher ROC AUC (0.98) and recall (0.93) which is more important for fraud detection — catching more fraud matters more than false alarms. A threshold of 0.3 is used instead of default 0.5.

---
