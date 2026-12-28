import math

from fastapi.testclient import TestClient

from src.api.main import THRESHOLD, app, preprocess

client = TestClient(app)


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
