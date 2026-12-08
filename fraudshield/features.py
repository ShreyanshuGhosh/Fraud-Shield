"""
Feature engineering shared by the DVC pipeline and the FastAPI service.

Keeping one implementation here means training and serving compute the
features the same way (no train/serve skew).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# Raw categorical columns. They are ordinal-encoded with an encoder fitted on
# the training data only; values never seen in training map to UNKNOWN_CODE.
CAT_COLS = ["merchant", "category", "gender", "city", "state", "job"]
UNKNOWN_CODE = -1

# Value used for history features when the card has no previous transaction.
NO_HISTORY = -1.0

# Final model input, in order.
# unix_time is deliberately not a feature: train and test are split by time,
# so a raw timestamp only tells the model "which period", which does not
# generalise to future transactions.
FEATURE_COLUMNS = [
    # categorical (encoded)
    "merchant", "category", "gender", "city", "state", "job",
    # raw numeric
    "amt", "zip", "lat", "long", "city_pop", "merch_lat", "merch_long",
    # per-transaction
    "hour", "day_of_week", "age", "distance_km",
    # per-card history (computed from the card's earlier transactions only)
    "secs_since_last_txn", "card_txn_count_1h", "card_txn_count_24h",
    "amt_to_card_mean", "is_new_merchant",
]

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres. Works on scalars and arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_card_history(df):
    """
    Add per-card features that use only transactions *before* the current one.

    Expects columns: cc_num, trans_dt (datetime64), amt, merchant.
    Adds:
      secs_since_last_txn  seconds since the card's previous transaction (NaN if none)
      card_txn_count_1h    number of the card's previous transactions in the last hour
      card_txn_count_24h   same, last 24 hours
      card_amt_mean_prev   mean amount of the card's previous transactions (NaN if none)
      is_new_merchant      1 if the card has never been used at this merchant before

    Returns a new frame with the original index and row order.
    """
    out = df.sort_values(["cc_num", "trans_dt"], kind="mergesort").copy()
    by_card = out.groupby("cc_num", sort=False)

    out["secs_since_last_txn"] = by_card["trans_dt"].diff().dt.total_seconds()

    prev_n = by_card.cumcount()
    prev_sum = by_card["amt"].cumsum() - out["amt"]
    out["card_amt_mean_prev"] = (prev_sum / prev_n).where(prev_n > 0)

    # Time-window counts. The frame is sorted by (cc_num, trans_dt), and
    # groupby(sort=False) keeps that order, so the result lines up row for row.
    timed = out.set_index("trans_dt")
    for window, col in [("1h", "card_txn_count_1h"), ("24h", "card_txn_count_24h")]:
        counts = timed.groupby("cc_num", sort=False)["amt"].rolling(window).count()
        out[col] = counts.to_numpy().astype(int) - 1  # exclude the current transaction

    out["is_new_merchant"] = (
        out.groupby(["cc_num", "merchant"], sort=False).cumcount() == 0
    ).astype(int)

    return out.loc[df.index]


def add_row_features(df):
    """
    Add features computed from the transaction itself.

    Expects columns: trans_dt, dob (datetime64), lat, long, merch_lat,
    merch_long, amt, card_amt_mean_prev.
    """
    out = df.copy()
    out["hour"] = out["trans_dt"].dt.hour
    out["day_of_week"] = out["trans_dt"].dt.dayofweek
    # Age at the time of the transaction, not at "today".
    out["age"] = (out["trans_dt"] - out["dob"]).dt.days / 365.25
    out["distance_km"] = haversine_km(out["lat"], out["long"],
                                      out["merch_lat"], out["merch_long"])
    out["amt_to_card_mean"] = out["amt"] / out["card_amt_mean_prev"]
    return out


def fill_no_history(df):
    """Replace missing history values (first transaction of a card) with NO_HISTORY."""
    out = df.copy()
    for col in ["secs_since_last_txn", "amt_to_card_mean"]:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(NO_HISTORY)
    return out


def fit_encoder(train_df):
    """Fit the categorical encoder on training data only."""
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=UNKNOWN_CODE,
        dtype=np.int64,
    )
    encoder.fit(train_df[CAT_COLS].astype(str))
    return encoder


def encode(df, encoder):
    """Encode CAT_COLS with a fitted encoder. Unseen values become UNKNOWN_CODE."""
    out = df.copy()
    out[CAT_COLS] = encoder.transform(out[CAT_COLS].astype(str))
    return out


def build_model_input(df, encoder):
    """
    From a frame that already has the card-history columns, produce the
    model input matrix (FEATURE_COLUMNS, in order).
    """
    out = add_row_features(df)
    out = fill_no_history(out)
    out = encode(out, encoder)
    return out[FEATURE_COLUMNS]
