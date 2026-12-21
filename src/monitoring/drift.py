"""Drift detection (PSI and Kolmogorov-Smirnov) and bounded live prediction buffer."""

import json
import threading
from collections import deque
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

PSI_WATCH_THRESHOLD = 0.1
PSI_ALERT_THRESHOLD = 0.2
EPSILON = 1e-6


def load_reference_distribution(path: Path) -> dict:
    """Load precomputed training-set histogram summaries from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def classify_psi(psi_value: float) -> str:
    """Map a PSI value to standard monitoring severity levels."""
    if psi_value >= PSI_ALERT_THRESHOLD:
        return "alert"
    if psi_value >= PSI_WATCH_THRESHOLD:
        return "watch"
    return "ok"


def compute_psi_from_proportions(
    expected_props: np.ndarray | list[float],
    actual_props: np.ndarray | list[float],
    eps: float = EPSILON,
) -> float:
    """Compute Population Stability Index between two discrete probability vectors."""
    exp = np.asarray(expected_props, dtype=np.float64)
    act = np.asarray(actual_props, dtype=np.float64)
    if exp.size == 0 or act.size == 0 or exp.size != act.size:
        return 0.0

    exp_sum = exp.sum()
    act_sum = act.sum()
    if exp_sum <= 0 or act_sum <= 0:
        return 0.0

    # Normalize, then floor empty bins with eps so log(act / exp) never divides by zero.
    exp = np.maximum(exp / exp_sum, eps)
    act = np.maximum(act / act_sum, eps)
    exp = exp / exp.sum()
    act = act / act.sum()

    psi = np.sum((act - exp) * np.log(act / exp))
    return float(max(0.0, psi))


def compute_psi(
    expected_props: list[float] | np.ndarray,
    actual_values: list[float] | np.ndarray,
    bin_edges: list[float] | np.ndarray,
    eps: float = EPSILON,
) -> float:
    """Compute PSI for raw live values against reference bin edges and proportions."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    exp = np.asarray(expected_props, dtype=np.float64)
    if edges.size < 2 or exp.size != edges.size - 1:
        return 0.0

    arr = np.asarray(actual_values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return 0.0

    # Open the outer edges to +/-inf so shifted out-of-range values land in tail bins.
    bounded_edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    counts, _ = np.histogram(valid, bins=bounded_edges)
    actual_props = counts / valid.size
    return compute_psi_from_proportions(exp, actual_props, eps=eps)


def compute_ks(
    reference_values: list[float] | np.ndarray,
    current_values: list[float] | np.ndarray,
) -> tuple[float, float]:
    """Run a two-sample Kolmogorov-Smirnov test, ignoring NaNs safely."""
    ref = np.asarray(reference_values, dtype=np.float64)
    cur = np.asarray(current_values, dtype=np.float64)
    ref_valid = ref[~np.isnan(ref)]
    cur_valid = cur[~np.isnan(cur)]
    if ref_valid.size == 0 or cur_valid.size == 0:
        return 0.0, 1.0

    result = ks_2samp(ref_valid, cur_valid)
    return float(result.statistic), float(result.pvalue)


def reference_sample_from_summary(summary: dict, n_samples: int = 1000) -> np.ndarray:
    """Reconstruct a deterministic sample from reference histogram bins for KS tests."""
    edges = np.asarray(summary["bin_edges"], dtype=np.float64)
    props = np.asarray(summary["bin_proportions"], dtype=np.float64)
    if edges.size < 2 or props.size == 0 or props.sum() <= 0:
        return np.array([], dtype=np.float64)

    props = props / props.sum()
    counts = np.round(props * n_samples).astype(int)
    if counts.sum() == 0:
        counts[int(np.argmax(props))] = 1

    feature_type = summary.get("feature_type", "continuous")
    chunks = []
    for i, count in enumerate(counts):
        if count <= 0:
            continue
        if feature_type == "binary":
            val = 0.0 if i == 0 else 1.0
            chunks.append(np.full(count, val, dtype=np.float64))
        else:
            lo, hi = edges[i], edges[i + 1]
            chunks.append(np.linspace(lo, hi, count, endpoint=False, dtype=np.float64))

    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)


class LivePredictionBuffer:
    """Thread-safe bounded ring buffer holding recent monitored features and scores."""

    def __init__(self, monitored_features: list[str], max_size: int = 500) -> None:
        self.monitored_features = list(monitored_features)
        self._records: deque[tuple[dict[str, float], float]] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def record(self, feature_values: dict[str, float], probability: float) -> None:
        """Append only monitored numeric features and score (no raw request PII)."""
        filtered = {
            feat: float(feature_values[feat]) if feat in feature_values else float("nan")
            for feat in self.monitored_features
        }
        with self._lock:
            self._records.append((filtered, float(probability)))

    def snapshot(self) -> tuple[list[dict[str, float]], list[float]]:
        """Return a shallow copy of buffered feature rows and predicted scores."""
        with self._lock:
            rows = [r[0] for r in self._records]
            scores = [r[1] for r in self._records]
        return rows, scores

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


def evaluate_drift(
    reference: dict,
    live_rows: list[dict[str, float]],
    live_scores: list[float],
    ref_samples_cache: dict[str, np.ndarray] | None = None,
) -> dict:
    """Compute PSI and KS statistics for every monitored feature and model score."""
    n_samples = len(live_rows)
    feature_reports = {}
    max_psi = 0.0
    n_watch = 0
    n_alert = 0

    for feat, summary in reference.get("features", {}).items():
        vals = np.array([row.get(feat, float("nan")) for row in live_rows], dtype=np.float64)
        missing_rate = float(np.isnan(vals).mean()) if n_samples > 0 else 0.0
        psi = compute_psi(summary["bin_proportions"], vals, summary["bin_edges"])

        ref_sample = (
            ref_samples_cache[feat]
            if ref_samples_cache and feat in ref_samples_cache
            else reference_sample_from_summary(summary)
        )
        ks_stat, ks_pval = compute_ks(ref_sample, vals)
        status = classify_psi(psi)

        max_psi = max(max_psi, psi)
        if status == "watch":
            n_watch += 1
        elif status == "alert":
            n_alert += 1

        feature_reports[feat] = {
            "psi": round(psi, 6),
            "status": status,
            "ks_stat": round(ks_stat, 6),
            "ks_pvalue": round(ks_pval, 6),
            "missing_rate": round(missing_rate, 6),
        }

    score_summary = reference.get("score_distribution")
    score_report = None
    if score_summary:
        score_arr = np.asarray(live_scores, dtype=np.float64)
        score_psi = compute_psi(score_summary["bin_proportions"], score_arr, score_summary["bin_edges"])
        score_ref = (
            ref_samples_cache["__score__"]
            if ref_samples_cache and "__score__" in ref_samples_cache
            else reference_sample_from_summary(score_summary)
        )
        score_ks, score_p = compute_ks(score_ref, score_arr)
        score_report = {
            "psi": round(score_psi, 6),
            "status": classify_psi(score_psi),
            "ks_stat": round(score_ks, 6),
            "ks_pvalue": round(score_p, 6),
        }

    return {
        "n_samples": n_samples,
        "max_psi": round(max_psi, 6),
        "n_watch": n_watch,
        "n_alert": n_alert,
        "score_drift": score_report,
        "features": feature_reports,
    }
