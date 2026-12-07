from fastapi.testclient import TestClient

from src.api.main import app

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
