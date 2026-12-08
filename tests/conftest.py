import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fraudshield.features import (  # noqa: E402
    FEATURE_COLUMNS, add_card_history, build_model_input, fit_encoder,
)


def make_raw(n=400, seed=0):
    """Small synthetic dataset with the raw Kaggle columns."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2019-01-01")
    df = pd.DataFrame({
        "trans_dt": start + pd.to_timedelta(np.sort(rng.integers(0, 90 * 86400, n)), unit="s"),
        "cc_num": rng.choice([111, 222, 333, 444], n),
        "merchant": rng.choice(["fraud_A", "fraud_B", "fraud_C"], n),
        "category": rng.choice(["grocery_pos", "misc_net", "travel"], n),
        "amt": rng.gamma(2, 40, n).round(2) + 1,
        "gender": rng.choice(["M", "F"], n),
        "city": rng.choice(["Columbia", "Orient"], n),
        "state": rng.choice(["SC", "WA"], n),
        "zip": rng.integers(10000, 99999, n),
        "lat": rng.uniform(30, 45, n),
        "long": rng.uniform(-120, -75, n),
        "city_pop": rng.integers(100, 1_000_000, n),
        "job": rng.choice(["Psychologist", "Engineer"], n),
        "dob": pd.Timestamp("1970-01-01") + pd.to_timedelta(rng.integers(0, 15000, n), unit="D"),
        "merch_lat": rng.uniform(30, 45, n),
        "merch_long": rng.uniform(-120, -75, n),
    })
    df["is_fraud"] = ((df["amt"] > 150) & (rng.random(n) < 0.7)).astype(int)
    return df


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Train a tiny model with the real feature code and save API artifacts."""
    out = tmp_path_factory.mktemp("models")
    raw = add_card_history(make_raw())
    encoder = fit_encoder(raw)
    X = build_model_input(raw, encoder)
    assert list(X.columns) == FEATURE_COLUMNS
    model = xgb.XGBClassifier(n_estimators=10, max_depth=3)
    model.fit(X, raw["is_fraud"])

    joblib.dump(model, out / "xgboost.pkl")
    joblib.dump(encoder, out / "encoder.pkl")
    (out / "metadata.json").write_text(json.dumps({
        "feature_columns": FEATURE_COLUMNS,
        "thresholds": {"xgboost": 0.5, "random_forest": 0.5},
    }))
    return out
