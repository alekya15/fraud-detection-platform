import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from src.monitoring.drift import (
    LivePredictionBuffer,
    evaluate_drift,
    load_reference_distribution,
    reference_sample_from_summary,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

app = FastAPI(title="Fraud Detection API")

# Load everything once, at startup
model = xgb.XGBClassifier()
model.load_model(str(MODELS_DIR / "xgboost_fraud_model.json"))

with open(MODELS_DIR / "feature_columns.json", encoding="utf-8") as f:
    FEATURE_COLUMNS = json.load(f)

with open(MODELS_DIR / "preprocessing_artifacts.json", encoding="utf-8") as f:
    ARTIFACTS = json.load(f)

REFERENCE_DIST = load_reference_distribution(MODELS_DIR / "reference_distribution.json")
MONITORED_FEATURES = list(REFERENCE_DIST.get("features", {}).keys())
REF_SAMPLES_CACHE = {
    feat: reference_sample_from_summary(summary)
    for feat, summary in REFERENCE_DIST.get("features", {}).items()
}
if "score_distribution" in REFERENCE_DIST:
    REF_SAMPLES_CACHE["__score__"] = reference_sample_from_summary(
        REFERENCE_DIST["score_distribution"]
    )

HIGH_CARD_FREQ_MAPS = ARTIFACTS["high_card_freq_maps"]
LOW_CARD_COLS = ARTIFACTS["low_card_cols"]
HIGH_CARD_COLS = ARTIFACTS["high_card_cols"]
CARD1_AMT_MEAN = ARTIFACTS["card1_amt_mean"]
CARD1_AMT_STD = ARTIFACTS["card1_amt_std"]
ONE_HOT_COLS = [
    c for c in FEATURE_COLUMNS if c.startswith(tuple(f"{col}_" for col in LOW_CARD_COLS))
]

# Cost-optimal validation threshold (FN cost = 10x FP cost); override via THRESHOLD env var.
THRESHOLD = float(os.getenv("THRESHOLD", "0.63"))
DRIFT_WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "500"))

LIVE_BUFFER = LivePredictionBuffer(MONITORED_FEATURES, max_size=DRIFT_WINDOW_SIZE)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "fraud_api_requests_total",
    "Total HTTP requests handled by Fraud Detection API",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "fraud_api_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
)
FRAUD_PROBABILITY_HIST = Histogram(
    "fraud_prediction_probability",
    "Distribution of predicted fraud probabilities",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.63, 0.75, 0.9, 1.0],
)
DRIFT_PSI_GAUGE = Gauge(
    "fraud_feature_drift_psi",
    "Population Stability Index (PSI) per monitored feature and score",
    ["feature"],
)
DRIFT_KS_GAUGE = Gauge(
    "fraud_feature_drift_ks_stat",
    "Kolmogorov-Smirnov statistic per monitored feature and score",
    ["feature"],
)
DRIFT_MAX_PSI_GAUGE = Gauge(
    "fraud_drift_max_psi",
    "Maximum PSI across all monitored features in the current per-pod buffer",
)
DRIFT_BUFFER_SIZE_GAUGE = Gauge(
    "fraud_drift_buffer_samples",
    "Number of recent predictions currently stored in the per-pod buffer",
)


class RawTransaction(BaseModel):
    # Accepts any raw transaction fields as a flat dict, e.g.
    # {"TransactionAmt": 250.0, "card1": 4663, "ProductCD": "W", ...}
    fields: dict


def preprocess(raw: dict) -> pd.DataFrame:
    row = dict(raw)  # work on a copy

    # 1. Frequency-encode high-cardinality columns (preserve missing as NaN, matching training)
    for col in HIGH_CARD_COLS:
        raw_val = row.get(col)
        if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
            row[f"{col}_freq"] = np.nan
        else:
            freq_map = HIGH_CARD_FREQ_MAPS.get(col, {})
            row[f"{col}_freq"] = freq_map.get(str(raw_val), 0.0)  # unseen category -> 0
        row.pop(col, None)

    # 2. amt_zscore, using this card's training-time mean/std
    card1 = str(row.get("card1"))
    amt = row.get("TransactionAmt")
    mean = CARD1_AMT_MEAN.get(card1)
    std = CARD1_AMT_STD.get(card1)
    if amt is not None and mean is not None and std:
        row["amt_zscore"] = (amt - mean) / (std + 1e-6)
    else:
        row["amt_zscore"] = 0.0  # unseen card or missing amount -> treat as average

    # 3. card1_txn_count: not knowable from a single incoming transaction
    #    without a live data store, so default to 0 for now (documented gap)
    row.setdefault("card1_txn_count", 0)

    # 4. One-hot encode low-cardinality columns
    df_row = pd.DataFrame([row])
    present_low_card = [c for c in LOW_CARD_COLS if c in df_row.columns]
    df_row = pd.get_dummies(df_row, columns=present_low_card, dummy_na=True)

    # 5. Align to exact training column order: inactive one-hot dummies must be 0.0 (not NaN)
    df_row = df_row.reindex(columns=FEATURE_COLUMNS)
    df_row[ONE_HOT_COLS] = df_row[ONE_HOT_COLS].fillna(0.0)
    return df_row.astype("float32")


def _compute_and_update_drift_gauges() -> dict:
    live_rows, live_scores = LIVE_BUFFER.snapshot()
    DRIFT_BUFFER_SIZE_GAUGE.set(len(live_rows))
    if not live_rows:
        DRIFT_MAX_PSI_GAUGE.set(0.0)
        return {
            "n_samples": 0,
            "max_psi": 0.0,
            "n_watch": 0,
            "n_alert": 0,
            "score_drift": None,
            "features": {},
        }

    report = evaluate_drift(
        REFERENCE_DIST, live_rows, live_scores, ref_samples_cache=REF_SAMPLES_CACHE
    )
    DRIFT_MAX_PSI_GAUGE.set(report["max_psi"])
    for feat, stats in report["features"].items():
        DRIFT_PSI_GAUGE.labels(feature=feat).set(stats["psi"])
        DRIFT_KS_GAUGE.labels(feature=feat).set(stats["ks_stat"])
    if report["score_drift"]:
        DRIFT_PSI_GAUGE.labels(feature="fraud_probability").set(report["score_drift"]["psi"])
        DRIFT_KS_GAUGE.labels(feature="fraud_probability").set(report["score_drift"]["ks_stat"])
    return report


@app.get("/health")
def health():
    start = time.perf_counter()
    REQUEST_COUNT.labels(endpoint="/health", method="GET", status="200").inc()
    REQUEST_LATENCY.labels(endpoint="/health").observe(time.perf_counter() - start)
    return {"status": "ok", "n_features": len(FEATURE_COLUMNS)}


@app.post("/predict")
def predict(txn: RawTransaction):
    start = time.perf_counter()
    row = preprocess(txn.fields)
    prob = float(model.predict_proba(row)[0, 1])

    first_row = row.iloc[0]
    monitored_vals = {feat: float(first_row[feat]) for feat in MONITORED_FEATURES}
    LIVE_BUFFER.record(monitored_vals, prob)

    FRAUD_PROBABILITY_HIST.observe(prob)
    REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="200").inc()
    REQUEST_LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - start)
    return {"fraud_probability": prob, "is_fraud": prob >= THRESHOLD}


@app.get("/drift")
def drift():
    return _compute_and_update_drift_gauges()


@app.get("/metrics")
def metrics():
    _compute_and_update_drift_gauges()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
