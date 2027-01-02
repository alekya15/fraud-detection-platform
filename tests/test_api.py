import math

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import (
    CARD1_AMT_MEAN,
    CARD1_AMT_STD,
    FEATURE_COLUMNS,
    HIGH_CARD_COLS,
    HIGH_CARD_FREQ_MAPS,
    LOW_CARD_COLS,
    THRESHOLD,
    app,
    model,
    preprocess,
)

client = TestClient(app)


def _offline_batch_preprocess(raw_rows: list[dict]) -> pd.DataFrame:
    """Replicate notebook batch preprocessing for parity comparison."""
    df = pd.DataFrame(raw_rows)
    for col in HIGH_CARD_COLS:
        if col in df.columns:
            freq_map = HIGH_CARD_FREQ_MAPS.get(col, {})
            df[f"{col}_freq"] = df[col].map(
                lambda v, fm=freq_map: np.nan
                if v is None or (isinstance(v, float) and np.isnan(v))
                else fm.get(str(v), 0.0)
            )
            df = df.drop(columns=[col])
        else:
            df[f"{col}_freq"] = np.nan

    amt_zscores = []
    for _, r in df.iterrows():
        c1 = str(r.get("card1"))
        amt = r.get("TransactionAmt")
        mean = CARD1_AMT_MEAN.get(c1)
        std = CARD1_AMT_STD.get(c1)
        if amt is not None and not pd.isna(amt) and mean is not None and std:
            amt_zscores.append((float(amt) - mean) / (std + 1e-6))
        else:
            amt_zscores.append(0.0)
    df["amt_zscore"] = amt_zscores
    if "card1_txn_count" not in df.columns:
        df["card1_txn_count"] = 0

    present_low = [c for c in LOW_CARD_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=present_low, dummy_na=True)
    one_hot_cols = [c for c in FEATURE_COLUMNS if c.startswith(tuple(f"{col}_" for col in LOW_CARD_COLS))]
    df = df.reindex(columns=FEATURE_COLUMNS)
    df[one_hot_cols] = df[one_hot_cols].fillna(0.0)
    return df.astype("float32")


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_features"] == 479


def test_predict_valid_payload_returns_probability():
    payload = {
        "fields": {
            "TransactionAmt": 250.0,
            "card1": 4663,
            "ProductCD": "W",
            "card1_txn_count": 1,
        }
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "fraud_probability" in body
    assert isinstance(body["fraud_probability"], float)
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)


def test_predict_invalid_payload_returns_validation_error():
    response = client.post("/predict", json={"wrong_field": {}})
    assert response.status_code == 422


def test_default_threshold_is_cost_optimal():
    assert THRESHOLD == 0.63


def test_preprocess_matches_training_encoding_for_missing_and_dummies():
    df_row = preprocess({"TransactionAmt": 250.0, "card1": 4663, "ProductCD": "W"})
    assert df_row["ProductCD_W"].iloc[0] == 1.0
    assert df_row["ProductCD_C"].iloc[0] == 0.0
    assert df_row["card6_debit"].iloc[0] == 0.0
    assert math.isnan(df_row["DeviceInfo_freq"].iloc[0])


def test_api_preprocess_matches_offline_batch_scores():
    sample_rows = [
        {
            "TransactionAmt": 68.5,
            "card1": 13926,
            "ProductCD": "W",
            "card4": "discover",
            "card6": "credit",
            "M4": "M2",
            "P_emaildomain": "gmail.com",
            "DeviceInfo": None,
            "V258": 1.0,
            "V70": 0.0,
            "V201": 1.0,
            "C8": 0.0,
            "card1_txn_count": 43,
        },
        {
            "TransactionAmt": 250.0,
            "card1": 4663,
            "ProductCD": "C",
            "card4": "visa",
            "card6": "debit",
            "M4": None,
            "P_emaildomain": "yahoo.com",
            "DeviceInfo": "Windows",
            "V258": 2.0,
            "V70": 1.0,
            "V201": 2.0,
            "C8": 3.0,
            "card1_txn_count": 12,
        },
        {
            "TransactionAmt": 15.0,
            "card1": 999999,
            "ProductCD": "H",
            "card4": "mastercard",
            "card6": "debit",
            "M4": "M0",
            "P_emaildomain": None,
            "DeviceInfo": "iOS Device",
            "V258": 0.0,
            "V70": 0.0,
            "V201": 0.0,
            "C8": 1.0,
            "card1_txn_count": 1,
        },
    ]
    X_batch = _offline_batch_preprocess(sample_rows)
    batch_probs = model.predict_proba(X_batch)[:, 1]

    for row, expected_prob in zip(sample_rows, batch_probs, strict=True):
        resp = client.post("/predict", json={"fields": row})
        assert resp.status_code == 200
        api_prob = resp.json()["fraud_probability"]
        assert abs(api_prob - float(expected_prob)) < 1e-6


def test_metrics_endpoint_exposes_prometheus_series():
    client.post(
        "/predict",
        json={"fields": {"TransactionAmt": 100.0, "card1": 4663, "ProductCD": "W"}},
    )
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "fraud_api_requests_total" in text
    assert "fraud_api_request_latency_seconds" in text
    assert "fraud_prediction_probability" in text
    assert "fraud_feature_drift_psi" in text
    assert "fraud_feature_drift_ks_stat" in text
    assert "fraud_drift_max_psi" in text
