"""
src/1_preprocess.py
─────────────────────────────────────────────────────────────
DVC Stage 1: DATA PREPROCESSING

Reads from:   ../data/FraudTrain.csv
              ../data/FraudTest.csv
Writes to:    ../data/processed_train.csv
              ../data/processed_test.csv
              ../models/encoder.pkl

RUN: python src/1_preprocess.py
  OR: dvc repro preprocess  (from inside dvc-pipeline2/)
"""

import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fraudshield.features import (  # noqa: E402
    FEATURE_COLUMNS, add_card_history, build_model_input, fit_encoder,
)

# ── Load params ───────────────────────────────────────────────
with open("params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)

TRAIN_PATH      = params["data"]["train_path"]
TEST_PATH       = params["data"]["test_path"]
PROCESSED_TRAIN = params["data"]["processed_train"]
PROCESSED_TEST  = params["data"]["processed_test"]
MODELS_DIR      = params["data"]["models_dir"]

RAW_COLS = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
    "gender", "city", "state", "zip", "lat", "long", "city_pop", "job",
    "dob", "merch_lat", "merch_long", "is_fraud",
]


def load_data():
    print(f"[INFO] Loading: {TRAIN_PATH}")
    train_df = pd.read_csv(TRAIN_PATH, usecols=RAW_COLS)
    print(f"[INFO] Loading: {TEST_PATH}")
    test_df = pd.read_csv(TEST_PATH, usecols=RAW_COLS)
    print(f"[INFO] Train shape: {train_df.shape}")
    print(f"[INFO] Test shape:  {test_df.shape}")
    return train_df, test_df


def card_history(train_df, test_df):
    """
    Compute per-card history features on train+test together.

    The test period comes after the training period, so a test transaction's
    history includes the card's earlier (training-period) transactions, as it
    would in production. Only earlier transactions and no labels are used.
    """
    train_df = train_df.assign(_split="train")
    test_df = test_df.assign(_split="test")
    both = pd.concat([train_df, test_df], ignore_index=True)
    both["trans_dt"] = pd.to_datetime(both["trans_date_trans_time"])
    both["dob"] = pd.to_datetime(both["dob"])
    both = add_card_history(both)
    print("[INFO] Card history features done "
          "(time since last txn, 1h/24h velocity, amount vs card mean, new merchant)")

    train_df = both[both["_split"] == "train"].sort_values("trans_dt", kind="mergesort")
    test_df = both[both["_split"] == "test"].sort_values("trans_dt", kind="mergesort")
    return train_df, test_df


def build_features(train_df, test_df):
    # Encoder is fitted on training data only, then applied to test.
    encoder = fit_encoder(train_df)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(encoder, os.path.join(MODELS_DIR, "encoder.pkl"))
    print(f"[INFO] Encoder fitted on train only, saved to {MODELS_DIR}/encoder.pkl")

    train_out = build_model_input(train_df, encoder)
    test_out = build_model_input(test_df, encoder)
    train_out["is_fraud"] = train_df["is_fraud"].to_numpy()
    test_out["is_fraud"] = test_df["is_fraud"].to_numpy()

    unseen = (test_out[["merchant", "city", "job"]] == -1).mean()
    print(f"[INFO] Share of test rows with unseen values:\n{unseen.to_string()}")
    return train_out, test_out


def save_processed(train_df, test_df):
    train_df.to_csv(PROCESSED_TRAIN, index=False)
    test_df.to_csv(PROCESSED_TEST, index=False)
    print(f"[INFO] Saved: {PROCESSED_TRAIN}  shape={train_df.shape}")
    print(f"[INFO] Saved: {PROCESSED_TEST}   shape={test_df.shape}")


def main():
    print("\n" + "=" * 50)
    print("  STAGE 1: PREPROCESSING")
    print("=" * 50)
    train_df, test_df = load_data()
    train_df, test_df = card_history(train_df, test_df)
    train_df, test_df = build_features(train_df, test_df)
    assert list(train_df.columns[:-1]) == FEATURE_COLUMNS
    save_processed(train_df, test_df)
    print("\n[DONE] Preprocessing complete.")


if __name__ == "__main__":
    main()
