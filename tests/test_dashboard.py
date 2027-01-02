import json
from pathlib import Path

from dashboard.helpers import (
    classify_drift_badge,
    parse_prometheus_metrics,
    sample_transaction_from_reference,
    summarize_drift_payload,
)

SAMPLE_METRICS = """
# HELP fraud_api_requests_total Total HTTP requests handled by Fraud Detection API
# TYPE fraud_api_requests_total counter
fraud_api_requests_total{endpoint="/health",method="GET",status="200"} 10.0
fraud_api_requests_total{endpoint="/predict",method="POST",status="200"} 100.0
# HELP fraud_api_request_latency_seconds Request latency in seconds
# TYPE fraud_api_request_latency_seconds histogram
fraud_api_request_latency_seconds_bucket{endpoint="/predict",le="0.005"} 20.0
fraud_api_request_latency_seconds_bucket{endpoint="/predict",le="0.01"} 60.0
fraud_api_request_latency_seconds_bucket{endpoint="/predict",le="0.025"} 95.0
fraud_api_request_latency_seconds_bucket{endpoint="/predict",le="0.05"} 100.0
fraud_api_request_latency_seconds_bucket{endpoint="/predict",le="+Inf"} 100.0
fraud_api_request_latency_seconds_count{endpoint="/predict"} 100.0
# HELP fraud_prediction_probability Distribution of predicted fraud probabilities
# TYPE fraud_prediction_probability histogram
fraud_prediction_probability_bucket{le="0.05"} 20.0
fraud_prediction_probability_bucket{le="0.1"} 40.0
fraud_prediction_probability_bucket{le="0.2"} 55.0
fraud_prediction_probability_bucket{le="0.3"} 65.0
fraud_prediction_probability_bucket{le="0.4"} 75.0
fraud_prediction_probability_bucket{le="0.5"} 80.0
fraud_prediction_probability_bucket{le="0.63"} 88.0
fraud_prediction_probability_bucket{le="0.75"} 92.0
fraud_prediction_probability_bucket{le="0.9"} 98.0
fraud_prediction_probability_bucket{le="1.0"} 100.0
fraud_prediction_probability_bucket{le="+Inf"} 100.0
fraud_prediction_probability_count 100.0
fraud_drift_buffer_samples 100.0
fraud_drift_max_psi 0.254
"""


def test_parse_prometheus_metrics_extracts_counts_percentiles_and_fraud_rate():
    parsed = parse_prometheus_metrics(SAMPLE_METRICS, threshold=0.63)
    assert parsed["total_requests"] == 110
    assert parsed["predict_requests"] == 100
    assert parsed["prediction_count"] == 100
    assert parsed["buffer_samples"] == 100
    assert parsed["max_psi"] == 0.254
    # p50 lies in (0.005, 0.01] -> 5ms + (50-20)/40 * 5ms = 8.75ms
    assert parsed["latency_p50_ms"] == 8.75
    # p95 is exact upper bound of 0.025 bucket -> 25.0ms
    assert parsed["latency_p95_ms"] == 25.0
    # 100 - 88 = 12 flagged out of 100 -> 0.12
    assert abs(parsed["fraud_rate"] - 0.12) < 1e-6
    assert len(parsed["score_bins"]) == 10
    assert sum(b["count"] for b in parsed["score_bins"]) == 100


def test_summarize_drift_payload_assigns_badges_and_sorts():
    sample_drift = {
        "n_samples": 50,
        "max_psi": 0.24,
        "n_watch": 1,
        "n_alert": 1,
        "score_drift": {"psi": 0.03, "status": "ok", "ks_stat": 0.05, "ks_pvalue": 0.9},
        "features": {
            "V70": {"psi": 0.12, "status": "watch", "ks_stat": 0.18, "ks_pvalue": 0.02, "missing_rate": 0.1},
            "V258": {"psi": 0.24, "status": "alert", "ks_stat": 0.45, "ks_pvalue": 0.0, "missing_rate": 0.5},
            "C8": {"psi": 0.02, "status": "ok", "ks_stat": 0.04, "ks_pvalue": 0.95, "missing_rate": 0.0},
        },
    }
    summary = summarize_drift_payload(sample_drift)
    assert summary["badge"] == "ALERT"
    assert [r["feature"] for r in summary["features"]] == ["V258", "V70", "C8"]
    assert classify_drift_badge(0.05, 0, 0) == "OK"
    assert classify_drift_badge(0.15, 1, 0) == "WATCH"
    assert classify_drift_badge(0.20, 0, 1) == "ALERT"


def test_simulator_samples_from_reference_without_dataset():
    ref_path = Path(__file__).resolve().parents[1] / "models" / "reference_distribution.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    normal = sample_transaction_from_reference(ref, shift_factor=0.0)
    shifted = sample_transaction_from_reference(ref, shift_factor=6.0)
    assert "TransactionAmt" in normal
    assert "card1" in normal
    assert shifted["V258"] >= 5.0
    assert shifted["C8"] >= 10.0
