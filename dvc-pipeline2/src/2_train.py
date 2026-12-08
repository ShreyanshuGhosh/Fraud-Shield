"""
src/2_train.py
─────────────────────────────────────────────────────────────
DVC Stage 2: MODEL TRAINING

Reads from:   ../data/processed_train.csv
Writes to:    ../models/random_forest.pkl
              ../models/xgboost.pkl
              ../models/metadata.json   (feature order + decision thresholds)

The last `val_fraction` of the (time-ordered) training data is held out to
pick each model's decision threshold. The test set is never used here.

No feature scaling: tree models split on thresholds, so scaling changes
nothing for them.

RUN: python src/2_train.py
  OR: dvc repro train  (from inside dvc-pipeline2/)
"""

import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fraudshield.features import CAT_COLS, FEATURE_COLUMNS  # noqa: E402
from fraudshield.modeling import best_f1_threshold, scale_pos_weight  # noqa: E402

# ── Load params ───────────────────────────────────────────────
with open("params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)

PROCESSED_TRAIN = params["data"]["processed_train"]
MODELS_DIR      = params["data"]["models_dir"]

TRAIN           = params["train"]
RANDOM_STATE    = TRAIN["random_state"]
IMBALANCE       = TRAIN["imbalance"]          # class_weight | smotenc | none
VAL_FRACTION    = TRAIN["val_fraction"]
RF_PARAMS       = TRAIN["random_forest"]
XGB_PARAMS      = TRAIN["xgboost"]


def load_train():
    df = pd.read_csv(PROCESSED_TRAIN)
    X, y = df[FEATURE_COLUMNS], df["is_fraud"]
    print(f"[INFO] X_train: {X.shape} | fraud rate: {y.mean()*100:.2f}%")
    return X, y


def time_split(X, y):
    """Processed train is time-ordered; hold out the most recent part."""
    cut = int(len(X) * (1 - VAL_FRACTION))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def resample(X, y):
    """
    SMOTENC: like SMOTE, but categorical columns take the most common value
    among the neighbours instead of being interpolated, so no fractional
    merchant/city codes are invented. Applied to training rows only.
    """
    from imblearn.over_sampling import SMOTENC

    cat_idx = [FEATURE_COLUMNS.index(c) for c in CAT_COLS]
    smote = SMOTENC(
        categorical_features=cat_idx,
        sampling_strategy=TRAIN["smotenc_sampling_strategy"],
        random_state=RANDOM_STATE,
    )
    print(f"[INFO] Before SMOTENC — fraud: {int(y.sum())}")
    X_res, y_res = smote.fit_resample(X, y)
    print(f"[INFO] After SMOTENC  — fraud: {int(y_res.sum())}")
    return X_res, y_res


def make_models(y):
    rf_params = dict(RF_PARAMS)
    xgb_params = dict(XGB_PARAMS, random_state=RANDOM_STATE)
    if IMBALANCE == "class_weight":
        rf_params["class_weight"] = "balanced_subsample"
        xgb_params["scale_pos_weight"] = scale_pos_weight(y)
        print(f"[INFO] Class weights: scale_pos_weight={xgb_params['scale_pos_weight']:.1f}")
    return {
        "random_forest": RandomForestClassifier(**rf_params),
        "xgboost": xgb.XGBClassifier(**xgb_params),
    }


def fit(models, X, y):
    if IMBALANCE == "smotenc":
        X, y = resample(X, y)
    for name, model in models.items():
        print(f"[INFO] Training {name} on {len(X)} rows ...")
        model.fit(X, y)
    return models


def main():
    print("\n" + "=" * 50)
    print("  STAGE 2: TRAINING")
    print("=" * 50)
    if IMBALANCE not in ("class_weight", "smotenc", "none"):
        raise ValueError(f"Unknown train.imbalance: {IMBALANCE}")

    X, y = load_train()
    X_fit, X_val, y_fit, y_val = time_split(X, y)
    print(f"[INFO] Fit rows: {len(X_fit)} | validation rows: {len(X_val)} "
          f"(fraud {int(y_val.sum())})")

    # 1) Fit on the earlier part, pick thresholds on the later part.
    models = fit(make_models(y_fit), X_fit, y_fit)
    thresholds = {}
    for name, model in models.items():
        prob = model.predict_proba(X_val)[:, 1]
        thresholds[name] = best_f1_threshold(y_val, prob)
        print(f"[INFO] {name}: best-F1 validation threshold = {thresholds[name]:.4f}")

    # 2) Refit on all training data with the same settings.
    if TRAIN["refit_on_full_train"]:
        models = fit(make_models(y), X, y)

    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        joblib.dump(model, path)
        print(f"[INFO] Saved: {path}")

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "thresholds": thresholds,
        "imbalance": IMBALANCE,
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Saved: {MODELS_DIR}/metadata.json")
    print("\n[DONE] Training complete.")


if __name__ == "__main__":
    main()
