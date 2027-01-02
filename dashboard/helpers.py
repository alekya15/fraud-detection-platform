"""Helper functions for Prometheus parsing, drift status formatting, and traffic simulation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_PATH = ROOT_DIR / "models" / "reference_distribution.json"

PSI_WATCH_THRESHOLD = 0.1
PSI_ALERT_THRESHOLD = 0.2

# Sampled one-hot columns in reference_distribution.json mapped back to raw API fields
ONE_HOT_SOURCE_COLS = {"card6_debit", "card6_credit", "M4_nan"}
SHIFT_TARGET_SCALES = {
    "V258": 1.0,
    "V70": 0.6,
    "V201": 1.0,
    "C8": 2.5,
    "V294": 1.0,
}

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)$"
)
_LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def load_reference_distribution(path: Path = DEFAULT_REFERENCE_PATH) -> dict[str, Any]:
    """Load precomputed reference histogram summaries from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_labels(raw_labels: str | None) -> dict[str, str]:
    if not raw_labels:
        return {}
    return {m.group(1): m.group(2) for m in _LABEL_PAIR_RE.finditer(raw_labels)}


def histogram_quantile(quantile: float, buckets: list[tuple[float, float]]) -> float | None:
    """Estimate a quantile from cumulative Prometheus buckets [(le, cumulative_count), ...]."""
    if not buckets:
        return None
    sorted_b = sorted(buckets, key=lambda pair: pair[0])
    total = sorted_b[-1][1]
    if total <= 0:
        return None

    target = quantile * total
    prev_le = 0.0
    prev_count = 0.0
    for le, count in sorted_b:
        if math.isinf(le):
            return prev_le
        if count >= target:
            bucket_count = count - prev_count
            if bucket_count <= 0:
                return le
            fraction = (target - prev_count) / bucket_count
            return prev_le + fraction * (le - prev_le)
        prev_le = le
        prev_count = count
    return prev_le


def estimate_fraud_rate(
    prob_buckets: list[tuple[float, float]], total_count: float, threshold: float
) -> float | None:
    """Estimate share of predictions >= threshold using Prometheus cumulative buckets."""
    if total_count <= 0 or not prob_buckets:
        return None

    sorted_b = sorted(prob_buckets, key=lambda pair: pair[0])
    prev_le = 0.0
    prev_count = 0.0
    below_or_eq = None
    for le, count in sorted_b:
        if abs(le - threshold) < 1e-9:
            below_or_eq = count
            break
        if le > threshold:
            if math.isinf(le):
                below_or_eq = prev_count
            else:
                span = le - prev_le
                frac = (threshold - prev_le) / span if span > 0 else 0.0
                below_or_eq = prev_count + frac * (count - prev_count)
            break
        prev_le = le
        prev_count = count

    if below_or_eq is None:
        below_or_eq = sorted_b[-1][1]
    flagged = max(0.0, total_count - below_or_eq)
    return min(1.0, flagged / total_count)


def parse_prometheus_metrics(metrics_text: str, threshold: float = 0.63) -> dict[str, Any]:
    """Parse Prometheus exposition text into dashboard KPIs and score bins."""
    requests_by_endpoint: dict[str, float] = {}
    latency_buckets_predict: list[tuple[float, float]] = []
    latency_buckets_all: dict[float, float] = {}
    prob_buckets: list[tuple[float, float]] = []
    prob_count = 0.0
    buffer_samples = 0.0
    max_psi = 0.0

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue

        name, raw_labels, raw_val = match.groups()
        val = float(raw_val)
        if math.isnan(val):
            continue
        labels = _parse_labels(raw_labels)

        if name == "fraud_api_requests_total":
            ep = labels.get("endpoint", "unknown")
            requests_by_endpoint[ep] = requests_by_endpoint.get(ep, 0.0) + val
        elif name == "fraud_api_request_latency_seconds_bucket":
            le_raw = labels.get("le", "")
            le_val = float("inf") if le_raw == "+Inf" else float(le_raw)
            if labels.get("endpoint") == "/predict":
                latency_buckets_predict.append((le_val, val))
            latency_buckets_all[le_val] = latency_buckets_all.get(le_val, 0.0) + val
        elif name == "fraud_prediction_probability_bucket":
            le_raw = labels.get("le", "")
            le_val = float("inf") if le_raw == "+Inf" else float(le_raw)
            prob_buckets.append((le_val, val))
        elif name == "fraud_prediction_probability_count":
            prob_count = val
        elif name == "fraud_drift_buffer_samples":
            buffer_samples = val
        elif name == "fraud_drift_max_psi":
            max_psi = val

    latency_source = (
        latency_buckets_predict
        if latency_buckets_predict and max(c for _, c in latency_buckets_predict) > 0
        else sorted(latency_buckets_all.items())
    )
    p50_sec = histogram_quantile(0.50, latency_source)
    p95_sec = histogram_quantile(0.95, latency_source)

    # Convert cumulative Prometheus buckets into per-bin counts for charting
    score_bins: list[dict[str, Any]] = []
    sorted_prob = sorted(prob_buckets, key=lambda pair: pair[0])
    prev_le = 0.0
    prev_c = 0.0
    for le, cum_c in sorted_prob:
        if math.isinf(le):
            continue
        bin_count = max(0.0, cum_c - prev_c)
        score_bins.append(
            {
                "bucket": f"{prev_le:.2f}-{le:.2f}",
                "upper_bound": le,
                "count": round(bin_count),
            }
        )
        prev_le = le
        prev_c = cum_c

    return {
        "total_requests": round(sum(requests_by_endpoint.values())),
        "predict_requests": round(requests_by_endpoint.get("/predict", 0.0)),
        "requests_by_endpoint": {k: round(v) for k, v in requests_by_endpoint.items()},
        "latency_p50_ms": round(p50_sec * 1000.0, 2) if p50_sec is not None else None,
        "latency_p95_ms": round(p95_sec * 1000.0, 2) if p95_sec is not None else None,
        "prediction_count": round(prob_count),
        "fraud_rate": estimate_fraud_rate(prob_buckets, prob_count, threshold),
        "score_bins": score_bins,
        "buffer_samples": round(buffer_samples),
        "max_psi": round(max_psi, 6),
    }


def classify_drift_badge(max_psi: float, n_watch: int = 0, n_alert: int = 0) -> str:
    """Return OK, WATCH, or ALERT badge text (never color-only)."""
    if n_alert > 0 or max_psi >= PSI_ALERT_THRESHOLD:
        return "ALERT"
    if n_watch > 0 or max_psi >= PSI_WATCH_THRESHOLD:
        return "WATCH"
    return "OK"


def summarize_drift_payload(drift_json: dict[str, Any]) -> dict[str, Any]:
    """Normalize /drift JSON into summary stats and sorted feature rows."""
    features_dict = drift_json.get("features", {})
    rows = []
    for feat, stats in features_dict.items():
        psi_val = float(stats.get("psi", 0.0))
        status = str(stats.get("status", "ok")).upper()
        rows.append(
            {
                "feature": feat,
                "psi": psi_val,
                "status": status,
                "ks_stat": float(stats.get("ks_stat", 0.0)),
                "ks_pvalue": float(stats.get("ks_pvalue", 1.0)),
                "missing_rate": float(stats.get("missing_rate", 0.0)),
            }
        )
    rows.sort(key=lambda r: r["psi"], reverse=True)

    max_psi = float(drift_json.get("max_psi", 0.0))
    n_watch = int(drift_json.get("n_watch", 0))
    n_alert = int(drift_json.get("n_alert", 0))
    badge = classify_drift_badge(max_psi, n_watch=n_watch, n_alert=n_alert)

    return {
        "n_samples": int(drift_json.get("n_samples", 0)),
        "max_psi": max_psi,
        "n_watch": n_watch,
        "n_alert": n_alert,
        "badge": badge,
        "score_drift": drift_json.get("score_drift"),
        "features": rows,
    }


def _sample_from_histogram(summary: dict[str, Any], rng: np.random.Generator) -> float:
    edges = np.asarray(summary["bin_edges"], dtype=np.float64)
    props = np.asarray(summary["bin_proportions"], dtype=np.float64)
    props = props / props.sum()
    idx = int(rng.choice(len(props), p=props))
    lo, hi = float(edges[idx]), float(edges[idx + 1])
    if hi <= lo:
        return lo
    return float(rng.uniform(lo, hi))


def sample_transaction_from_reference(
    reference: dict[str, Any],
    shift_factor: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Sample a synthetic transaction payload from models/reference_distribution.json.

    Maps the 3 one-hot features (card6_debit, card6_credit, M4_nan) back to raw
    API fields (card6, M4) and samples the 17 numeric features from their bins.
    """
    if rng is None:
        rng = np.random.default_rng()

    features = reference.get("features", {})
    payload: dict[str, Any] = {
        "TransactionAmt": round(float(rng.lognormal(mean=4.3, sigma=0.75)), 2),
        "card1": int(rng.integers(1000, 18000)),
        "ProductCD": str(rng.choice(["W", "C", "R", "H", "S"], p=[0.74, 0.12, 0.06, 0.06, 0.02])),
    }

    # Map card6_debit / card6_credit back to raw "card6" (preserve None so card6_nan matches)
    p_debit = float(features.get("card6_debit", {}).get("mean", 0.74))
    p_credit = float(features.get("card6_credit", {}).get("mean", 0.25))
    p_other = max(0.0, 1.0 - p_debit - p_credit)
    card6_choice = rng.choice(["debit", "credit", None], p=[p_debit, p_credit, p_other])
    payload["card6"] = None if card6_choice is None else str(card6_choice)

    # Map M4_nan back to raw "M4" (include M4=None so dummy_na sets M4_nan=1.0)
    p_m4_nan = float(features.get("M4_nan", {}).get("mean", 0.48))
    if rng.random() < p_m4_nan:
        payload["M4"] = None
    else:
        payload["M4"] = str(rng.choice(["M0", "M1", "M2"], p=[0.64, 0.17, 0.19]))

    # Sample the remaining 17 numeric features directly
    for feat, summary in features.items():
        if feat in ONE_HOT_SOURCE_COLS:
            continue
        missing_rate = float(summary.get("missing_rate", 0.0))
        is_shift_target = shift_factor > 0.0 and feat in SHIFT_TARGET_SCALES
        if not is_shift_target and rng.random() < missing_rate:
            continue

        if is_shift_target and rng.random() < missing_rate:
            val = 0.0
        else:
            val = _sample_from_histogram(summary, rng)

        if is_shift_target:
            val += shift_factor * SHIFT_TARGET_SCALES[feat]

        payload[feat] = round(float(val), 4)

    return payload


def fetch_api_state(api_url: str, threshold: float = 0.63, timeout: float = 3.0) -> dict[str, Any]:
    """Fetch /health, /drift, and /metrics from the API with friendly error handling."""
    base = api_url.rstrip("/")
    try:
        health_resp = requests.get(f"{base}/health", timeout=timeout)
        health_resp.raise_for_status()
        drift_resp = requests.get(f"{base}/drift", timeout=timeout)
        drift_resp.raise_for_status()
        metrics_resp = requests.get(f"{base}/metrics", timeout=timeout)
        metrics_resp.raise_for_status()
    except requests.RequestException as exc:
        return {
            "ok": False,
            "error": (
                f"Cannot reach Fraud API at {base}. Make sure `kubectl port-forward "
                f"svc/fraud-api-service 8080:8000` (or the local API) is running. Details: {exc}"
            ),
        }

    return {
        "ok": True,
        "health": health_resp.json(),
        "drift": summarize_drift_payload(drift_resp.json()),
        "metrics": parse_prometheus_metrics(metrics_resp.text, threshold=threshold),
    }


def send_simulated_batch(
    api_url: str,
    reference: dict[str, Any],
    n_requests: int = 50,
    shift_factor: float = 0.0,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Send a batch of sampled transactions to POST /predict."""
    base = api_url.rstrip("/")
    rng = np.random.default_rng()
    probs: list[float] = []
    flagged = 0

    try:
        for _ in range(n_requests):
            fields = sample_transaction_from_reference(reference, shift_factor=shift_factor, rng=rng)
            resp = requests.post(f"{base}/predict", json={"fields": fields}, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            probs.append(float(body["fraud_probability"]))
            if body.get("is_fraud"):
                flagged += 1
    except requests.RequestException as exc:
        return {
            "ok": False,
            "sent": len(probs),
            "error": f"Failed while sending simulated traffic to {base}/predict: {exc}",
        }

    return {
        "ok": True,
        "sent": len(probs),
        "flagged": flagged,
        "avg_probability": round(float(np.mean(probs)), 4) if probs else 0.0,
    }
