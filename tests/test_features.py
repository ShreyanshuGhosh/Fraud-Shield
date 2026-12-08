import numpy as np
import pandas as pd
import pytest

from conftest import make_raw
from fraudshield.features import (
    FEATURE_COLUMNS, NO_HISTORY, UNKNOWN_CODE, add_card_history,
    build_model_input, encode, fit_encoder, haversine_km,
)
from fraudshield.modeling import best_f1_threshold, scale_pos_weight


def test_haversine_known_distance():
    # New York -> Los Angeles is about 3936 km
    d = haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
    assert d == pytest.approx(3936, rel=0.01)
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == pytest.approx(0.0)


def test_encoder_fit_on_train_and_unseen_maps_to_unknown():
    train = make_raw(50)
    encoder = fit_encoder(train)

    test = train.head(3).copy()
    test.loc[test.index[0], "merchant"] = "fraud_never_seen"
    enc_train = encode(train.head(3), encoder)
    enc_test = encode(test, encoder)

    # Same value -> same code in train and test
    assert enc_test["category"].tolist() == enc_train["category"].tolist()
    assert enc_test["merchant"].iloc[1:].tolist() == enc_train["merchant"].iloc[1:].tolist()
    # Unseen value -> the unknown code, not a code that belongs to another merchant
    assert enc_test["merchant"].iloc[0] == UNKNOWN_CODE


def _card_rows():
    t0 = pd.Timestamp("2020-01-01 10:00:00")
    return pd.DataFrame({
        "cc_num":   [1, 2, 1, 1, 1],
        "trans_dt": [t0, t0, t0 + pd.Timedelta("10min"), t0 + pd.Timedelta("50min"),
                     t0 + pd.Timedelta("2h")],
        "amt":      [10.0, 99.0, 30.0, 20.0, 100.0],
        "merchant": ["a", "a", "b", "a", "c"],
    })


def test_card_history_values():
    out = add_card_history(_card_rows())
    card1 = out[out["cc_num"] == 1]

    assert np.isnan(card1["secs_since_last_txn"].iloc[0])
    assert card1["secs_since_last_txn"].iloc[1:].tolist() == [600.0, 2400.0, 4200.0]
    assert card1["card_txn_count_1h"].tolist() == [0, 1, 2, 0]
    assert card1["card_txn_count_24h"].tolist() == [0, 1, 2, 3]
    assert np.isnan(card1["card_amt_mean_prev"].iloc[0])
    assert card1["card_amt_mean_prev"].iloc[1:].tolist() == [10.0, 20.0, 20.0]
    assert card1["is_new_merchant"].tolist() == [1, 1, 0, 1]

    # Card 2 is independent of card 1
    card2 = out[out["cc_num"] == 2].iloc[0]
    assert card2["card_txn_count_1h"] == 0 and card2["is_new_merchant"] == 1


def test_card_history_keeps_row_order():
    df = _card_rows()
    out = add_card_history(df)
    assert out.index.tolist() == df.index.tolist()
    assert out["amt"].tolist() == df["amt"].tolist()


def test_card_history_uses_only_the_past():
    df = _card_rows()
    changed = df.copy()
    changed.loc[4, "amt"] = 1_000_000.0  # change the last transaction only
    a = add_card_history(df).iloc[:4]
    b = add_card_history(changed).iloc[:4]
    pd.testing.assert_frame_equal(a.drop(columns="amt"), b.drop(columns="amt"))


def test_build_model_input_columns_and_no_history_fill():
    raw = add_card_history(make_raw(60))
    X = build_model_input(raw, fit_encoder(raw))
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()
    first = raw.groupby("cc_num").head(1).index
    assert (X.loc[first, "secs_since_last_txn"] == NO_HISTORY).all()
    assert (X.loc[first, "amt_to_card_mean"] == NO_HISTORY).all()


def test_age_is_at_transaction_time():
    raw = add_card_history(make_raw(20))
    X = build_model_input(raw, fit_encoder(raw))
    expected = (raw["trans_dt"] - raw["dob"]).dt.days / 365.25
    np.testing.assert_allclose(X["age"], expected)


def test_best_f1_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_f1_threshold(y, p)
    assert 0.3 < t <= 0.8
    assert ((p >= t).astype(int) == y).all()


def test_scale_pos_weight():
    assert scale_pos_weight([0, 0, 0, 1]) == 3.0
    with pytest.raises(ValueError):
        scale_pos_weight([0, 0])
