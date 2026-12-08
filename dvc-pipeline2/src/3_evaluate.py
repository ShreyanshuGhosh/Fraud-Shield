"""
src/3_evaluate.py
─────────────────────────────────────────────────────────────
DVC Stage 3: MODEL EVALUATION

Reads from:   ../models/random_forest.pkl
              ../models/xgboost.pkl
              ../models/metadata.json
              ../data/processed_test.csv
Writes to:    ../metrics/scores.json

ROC-AUC and PR-AUC are computed from predicted probabilities. Precision,
recall and F1 use the threshold chosen on validation data in stage 2.

RUN: python src/3_evaluate.py
  OR: dvc repro evaluate  (from inside dvc-pipeline2/)

View metrics:
  dvc metrics show
  dvc metrics diff
"""

import json
import os

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    roc_auc_score,
)

# ── Load params ───────────────────────────────────────────────
with open("params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)

PROCESSED_TEST = params["data"]["processed_test"]
MODELS_DIR     = params["data"]["models_dir"]
METRICS_DIR    = params["data"]["metrics_dir"]

PREFIX = {"random_forest": "rf", "xgboost": "xgb"}


def evaluate(name, model, threshold, X_test, y_test):
    print("\n" + "=" * 50)
    print(f"  {name.upper()}  (threshold={threshold:.4f}, from validation)")
    print("=" * 50)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))

    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    print(f"ROC AUC: {roc:.4f} | PR AUC: {pr:.4f}")

    r = classification_report(y_test, y_pred, output_dict=True)
    p = PREFIX[name]
    return {
        f"{p}_precision_fraud": round(r["1"]["precision"], 4),
        f"{p}_recall_fraud":    round(r["1"]["recall"], 4),
        f"{p}_f1_fraud":        round(r["1"]["f1-score"], 4),
        f"{p}_roc_auc":         round(roc, 4),
        f"{p}_pr_auc":          round(pr, 4),
        f"{p}_threshold":       round(threshold, 4),
    }


def main():
    print("\n" + "=" * 50)
    print("  STAGE 3: EVALUATION")
    print("=" * 50)
    with open(os.path.join(MODELS_DIR, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)

    test_df = pd.read_csv(PROCESSED_TEST)
    X_test = test_df[metadata["feature_columns"]]
    y_test = test_df["is_fraud"].to_numpy()
    print(f"[INFO] Test data: {X_test.shape}")

    all_metrics = {}
    for name in PREFIX:
        model = joblib.load(os.path.join(MODELS_DIR, f"{name}.pkl"))
        all_metrics.update(
            evaluate(name, model, metadata["thresholds"][name], X_test, y_test))

    os.makedirs(METRICS_DIR, exist_ok=True)
    path = os.path.join(METRICS_DIR, "scores.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[INFO] Metrics saved: {path}")
    print(json.dumps(all_metrics, indent=2))
    print("\n[DONE] Evaluation complete.")


if __name__ == "__main__":
    main()
