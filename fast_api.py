"""
FastAPI app for Fraud Detection

Run:  uvicorn fast_api:app --reload --port 8000
Docs: http://localhost:8000/docs

The client sends the raw transaction plus a few aggregates of the card's
earlier transactions (velocity, average amount, whether the merchant is new
for this card). In production those aggregates come from a feature store or
the transactions database; this service is stateless so it can run as many
replicas.
"""

import json
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from fraudshield.features import build_model_input

BASE_DIR   = Path(__file__).resolve().parent
MODEL_DIR  = Path(os.environ.get("MODEL_DIR", BASE_DIR / "models"))
STATIC_DIR = BASE_DIR / "static"
MODEL_FILES = [MODEL_DIR / name for name in ("xgboost.pkl", "encoder.pkl", "metadata.json")]


# ── Auto-pull models via DVC if missing ───────────────────────
def ensure_models():
    missing = [str(f) for f in MODEL_FILES if not f.exists()]
    if not missing:
        return

    print(f"Missing model file(s): {missing}. Trying `dvc pull` ...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "dvc", "pull"],
            check=True, capture_output=True, text=True, cwd=BASE_DIR,
        )
        print(result.stdout)
    except (subprocess.CalledProcessError, OSError) as e:
        detail = getattr(e, "stderr", None) or str(e)
        if "No module named dvc" in detail:
            detail = "DVC is not installed (pip install dvc)."
        raise RuntimeError(
            f"Model files missing and `dvc pull` failed: {detail}\n"
            "Either configure a DVC remote and run `dvc pull`, or run the "
            "pipeline (cd dvc-pipeline2 && dvc repro)."
        ) from e

    still_missing = [str(f) for f in MODEL_FILES if not f.exists()]
    if still_missing:
        raise RuntimeError(f"Model files still missing after `dvc pull`: {still_missing}")


ensure_models()

# ── Load model, encoder and metadata once at startup ──────────
model   = joblib.load(MODEL_DIR / "xgboost.pkl")
encoder = joblib.load(MODEL_DIR / "encoder.pkl")
with open(MODEL_DIR / "metadata.json", encoding="utf-8") as f:
    metadata = json.load(f)
THRESHOLD = float(metadata["thresholds"]["xgboost"])

app = FastAPI(
    title="Fraud Detection API",
    description="Predicts whether a credit card transaction is fraud or legit",
    version="2.0.0",
)

# ── Serve frontend UI ─────────────────────────────────────────
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Input schema ──────────────────────────────────────────────
class Transaction(BaseModel):
    # The transaction, as in the raw dataset
    trans_date_trans_time: datetime
    merchant:   str
    category:   str
    amt:        float = Field(gt=0)
    gender:     str
    city:       str
    state:      str
    zip:        int
    lat:        float = Field(ge=-90, le=90)
    long:       float = Field(ge=-180, le=180)
    city_pop:   int = Field(ge=0)
    job:        str
    dob:        date
    merch_lat:  float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    # Aggregates over the card's *earlier* transactions
    seconds_since_last_txn: Optional[float] = Field(
        ..., ge=0, description="Seconds since the card's previous transaction; null if none")
    txn_count_1h:  int = Field(..., ge=0, description="Card transactions in the previous hour")
    txn_count_24h: int = Field(..., ge=0, description="Card transactions in the previous 24 hours")
    card_mean_amt: Optional[float] = Field(
        ..., gt=0, description="Mean amount of the card's previous transactions; null if none")
    merchant_seen_before: bool = Field(
        ..., description="Has this card been used at this merchant before?")

    model_config = ConfigDict(json_schema_extra={
        "example": {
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
            "merchant_seen_before": True,
        }
    })


def to_frame(t: Transaction) -> pd.DataFrame:
    """Map the request onto the columns build_model_input expects."""
    row = t.model_dump()
    row["trans_dt"] = pd.Timestamp(row.pop("trans_date_trans_time"))
    row["dob"] = pd.Timestamp(row["dob"])
    row["secs_since_last_txn"] = (np.nan if row["seconds_since_last_txn"] is None
                                  else row["seconds_since_last_txn"])
    row["card_txn_count_1h"] = row["txn_count_1h"]
    row["card_txn_count_24h"] = row["txn_count_24h"]
    row["card_amt_mean_prev"] = (np.nan if row["card_mean_amt"] is None
                                 else row["card_mean_amt"])
    row["is_new_merchant"] = int(not row["merchant_seen_before"])
    return pd.DataFrame([row])


# ── Routes ────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def root():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "healthy", "model": "xgboost", "threshold": THRESHOLD}


@app.post("/predict")
def predict(transaction: Transaction):
    X = build_model_input(to_frame(transaction), encoder)
    fraud_prob = float(model.predict_proba(X)[0][1])
    prediction = int(fraud_prob >= THRESHOLD)

    return {
        "prediction"       : prediction,
        "label"            : "FRAUD" if prediction == 1 else "LEGIT",
        "fraud_probability": round(fraud_prob, 4),
        "legit_probability": round(1 - fraud_prob, 4),
        "threshold"        : round(THRESHOLD, 4),
    }
