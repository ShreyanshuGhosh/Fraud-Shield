import importlib
import sys

import pytest
from fastapi.testclient import TestClient

PAYLOAD = {
    "trans_date_trans_time": "2020-06-21 12:14:25",
    "merchant": "fraud_A",
    "category": "grocery_pos",
    "amt": 2.86,
    "gender": "M",
    "city": "Columbia",
    "state": "SC",
    "zip": 29209,
    "lat": 33.9659,
    "long": -80.9355,
    "city_pop": 333497,
    "job": "Engineer",
    "dob": "1968-03-19",
    "merch_lat": 33.986391,
    "merch_long": -81.200714,
    "seconds_since_last_txn": 86400,
    "txn_count_1h": 0,
    "txn_count_24h": 1,
    "card_mean_amt": 45.1,
    "merchant_seen_before": True,
}


@pytest.fixture(scope="module")
def client(model_dir, monkeypatch_module):
    monkeypatch_module.setenv("MODEL_DIR", str(model_dir))
    sys.modules.pop("fast_api", None)
    api = importlib.import_module("fast_api")
    return TestClient(api.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_root_serves_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Transaction Analyzer" in r.text


def test_predict(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] == ("FRAUD" if body["prediction"] else "LEGIT")
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["fraud_probability"] + body["legit_probability"] == pytest.approx(1.0, abs=1e-3)


def test_predict_unseen_categories_and_first_transaction(client):
    payload = dict(PAYLOAD, merchant="fraud_brand_new", city="Nowhere", job="Astronaut",
                   seconds_since_last_txn=None, card_mean_amt=None,
                   txn_count_1h=0, txn_count_24h=0, merchant_seen_before=False)
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text


def test_predict_accepts_browser_datetime_format(client):
    r = client.post("/predict", json=dict(PAYLOAD, trans_date_trans_time="2020-06-21T12:14"))
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("field,value", [
    ("amt", -5), ("lat", 200), ("txn_count_1h", -1), ("dob", "not-a-date"),
])
def test_predict_rejects_invalid_input(client, field, value):
    r = client.post("/predict", json=dict(PAYLOAD, **{field: value}))
    assert r.status_code == 422


def test_predict_requires_history_fields(client):
    payload = {k: v for k, v in PAYLOAD.items() if k != "txn_count_1h"}
    assert client.post("/predict", json=payload).status_code == 422
