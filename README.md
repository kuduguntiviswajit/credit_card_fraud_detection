# Credit Card Fraud Detection API

A production-ready fraud detection system built with XGBoost and FastAPI. Trained on 284,807 real credit card transactions, deployed to the cloud, and serving predictions in under 100ms.

**Live API:** https://creditcardfrauddetection-production-d4f0.up.railway.app/docs

---

## What this project does

Banks process millions of transactions every day, and only a tiny fraction are fraud — in this dataset, just 0.17%. The challenge isn't building a model that gets high accuracy (predicting "not fraud" every time gives you 99.83% accuracy, which is useless). The real challenge is catching the fraud cases that do exist, without flagging too many legitimate transactions and annoying customers.

This project tackles that problem end to end: data validation, feature engineering, five controlled ML experiments tracked with MLflow, a FastAPI service that makes predictions in real time, a Streamlit dashboard for monitoring, and a Dockerized deployment on Railway with a public URL.

---

## Results

The best model (XGBoost with scale_pos_weight) hit **PR-AUC of 0.806** on the held-out test set, with **78% recall** and **92.8% precision**. Inference latency is around **66ms** per request.

I ran five experiments before landing on this:

| # | Model | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| 1 | Logistic Regression (baseline) | 0.716 | 0.535 | 0.855 | 0.658 |
| 2 | LR + class_weight=balanced | 0.675 | 0.899 | 0.055 | 0.104 |
| 3 | Random Forest + class weights | 0.803 | 0.687 | 0.958 | 0.800 |
| **4** | **XGBoost + scale_pos_weight** | **0.806** | **0.778** | **0.928** | **0.846** |
| 5 | XGBoost + SMOTE | 0.801 | 0.788 | 0.788 | 0.788 |

Experiment 2 is interesting — balanced class weights gave 89.9% recall but destroyed precision (5.5%). That means it was flagging almost everything as fraud. Not useful in practice. XGBoost with scale_pos_weight hit the right balance.

---

## Tech stack

- **XGBoost** — gradient boosted trees, best performer across all experiments
- **FastAPI** — async API framework with automatic input validation and Swagger docs
- **Pydantic V2** — request/response schema validation; bad inputs are rejected before they hit the model
- **MLflow** — experiment tracking with SQLite backend; all 5 runs logged with params and metrics
- **Docker** — containerized the whole thing so it runs identically everywhere
- **Streamlit** — monitoring dashboard with live predictions and experiment comparison
- **Railway** — cloud deployment via Dockerfile, public HTTPS URL

---

## The dataset

Standard Kaggle credit card fraud dataset — 284,807 transactions from European cardholders over two days in September 2013. 492 of them are fraudulent (0.17%).

Features V1 through V28 are PCA-transformed components from the original bank data. The bank anonymized them for privacy reasons, which is exactly how real production fraud models work — raw transaction features never leave the bank's systems.

I split the data 60/20/20 (train/val/test) using stratified sampling to preserve the fraud rate in each split.

---

## Feature engineering

The raw dataset only has Time, Amount, and V1-V28. I engineered five additional features:

- **Amount_log** — log transform of Amount, reduces right skew
- **Hour** — extracted from Time; fraud patterns differ by time of day
- **Is_night** — binary flag for transactions between 11pm and 5am
- **Is_round_amount** — binary flag for round-dollar amounts (a known fraud signal)
- **Amount_zscore** — flags unusually large or small amounts relative to the dataset

After feature engineering, Time and raw Amount are dropped.

---

## How predictions work

Send a POST request to `/predict` with a transaction. The API runs feature engineering, passes the result through the model, and returns a fraud probability plus a business decision:

| Probability | Decision |
|---|---|
| >= 0.70 | BLOCK |
| 0.30 - 0.69 | REVIEW |
| < 0.30 | APPROVE |

Example response:
```json
{
  "fraud_probability": 0.0005,
  "decision": "APPROVE",
  "confidence": "HIGH",
  "model_version": "v1.0",
  "latency_ms": 66.82
}
```

The thresholds were chosen based on cost asymmetry — a missed fraud (false negative) costs roughly 10x more than a false alarm (false positive). The REVIEW bucket exists so borderline cases can be flagged for human review rather than auto-blocked.

---

## Running it locally

```bash
git clone https://github.com/kuduguntiviswajit/credit_card_fraud_detection.git
cd credit_card_fraud_detection

python -m venv venv
.\venv\Scripts\activate.bat  # Windows
# or: source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
uvicorn src.api.main:app --reload
```

Open http://127.0.0.1:8000/docs

To run tests:
```bash
pytest tests/test_api.py -v
```

All 7 tests should pass.

---

## Running with Docker

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

Open http://127.0.0.1:8000/docs

---

## Project structure

```
credit_card_fraud_detection/
├── src/
│   ├── data/
│   │   ├── validate.py       # data quality checks before training
│   │   └── split.py          # stratified train/val/test split
│   ├── features/
│   │   └── engineer.py       # feature engineering pipeline
│   ├── models/
│   │   └── train.py          # 5 experiments, all logged to MLflow
│   └── api/
│       ├── main.py           # FastAPI app
│       ├── schemas.py        # Pydantic input/output schemas
│       └── predict.py        # inference + decision logic
├── tests/
│   └── test_api.py           # 7 unit tests
├── monitoring/
│   └── dashboard.py          # Streamlit dashboard
├── models/
│   └── fraud_model_v1.pkl    # trained XGBoost model
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## A few decisions worth explaining

**Why PR-AUC and not accuracy?**
With 0.17% fraud rate, accuracy is meaningless. A model that predicts "not fraud" for every transaction gets 99.83% accuracy while catching zero fraud. PR-AUC measures performance specifically on the positive (fraud) class.

**Why scale_pos_weight instead of SMOTE?**
SMOTE generates synthetic fraud samples by interpolating between real ones. There's a risk it introduces patterns that don't exist in real fraud. scale_pos_weight=577 achieves the same mathematical effect (weighting fraud errors more heavily during training) without touching the data.

**Why FastAPI and not Flask?**
FastAPI handles concurrent requests asynchronously, validates inputs automatically via Pydantic before they reach the model, and generates interactive API docs out of the box. For a production ML API, it's a significantly better fit.

---

## Tests

```
tests/test_api.py::test_health_endpoint                PASSED
tests/test_api.py::test_predict_returns_valid_response PASSED
tests/test_api.py::test_predict_decision_is_valid      PASSED
tests/test_api.py::test_predict_probability_range      PASSED
tests/test_api.py::test_invalid_negative_amount        PASSED
tests/test_api.py::test_missing_field_rejected         PASSED
tests/test_api.py::test_confidence_is_valid            PASSED

7 passed in 0.87s
```

---

Built by Viswajit Kudugunti — [GitHub](https://github.com/kuduguntiviswajit)
