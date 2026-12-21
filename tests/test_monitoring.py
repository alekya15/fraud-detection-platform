import math

from src.monitoring.drift import (
    PSI_ALERT_THRESHOLD,
    PSI_WATCH_THRESHOLD,
    LivePredictionBuffer,
    classify_psi,
    compute_ks,
    compute_psi,
)


def test_psi_identical_distribution_is_near_zero():
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    expected = [0.25, 0.25, 0.25, 0.25]
    actual = [0.5, 1.5, 2.5, 3.5] * 25
    psi = compute_psi(expected, actual, edges)
    assert psi < 1e-6
    assert classify_psi(psi) == "ok"


def test_psi_shifted_distribution_triggers_alert():
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    expected = [0.25, 0.25, 0.25, 0.25]
    # All observations shifted into the top tail bin
    actual = [10.0, 12.0, 15.0, 20.0] * 25
    psi = compute_psi(expected, actual, edges)
    assert psi >= PSI_ALERT_THRESHOLD
    assert classify_psi(psi) == "alert"


def test_psi_thresholds_and_edge_cases():
    assert classify_psi(0.05) == "ok"
    assert classify_psi(PSI_WATCH_THRESHOLD) == "watch"
    assert classify_psi(PSI_ALERT_THRESHOLD) == "alert"

    edges = [0.0, 1.0, 2.0]
    expected = [0.5, 0.5]
    # All NaNs or empty array should return 0.0 safely without NaN/ZeroDivisionError
    assert compute_psi(expected, [float("nan"), float("nan")], edges) == 0.0
    assert compute_psi(expected, [], edges) == 0.0

    # Mixed NaNs and finite values should still produce a finite float
    psi = compute_psi([0.5, 0.5], [float("nan"), 0.2, 1.8], edges)
    assert math.isfinite(psi)
    assert psi < 1e-6


def test_ks_identical_and_separated_samples():
    ref = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
    stat_same, p_same = compute_ks(ref, ref)
    assert stat_same == 0.0
    assert p_same == 1.0

    shifted = [100.0, 101.0, 102.0, 103.0, 104.0] * 10
    stat_diff, p_diff = compute_ks(ref, shifted)
    assert stat_diff == 1.0
    assert p_diff < 0.01


def test_ks_handles_nans_and_empty_safely():
    stat_nan, p_nan = compute_ks([1.0, 2.0], [float("nan"), float("nan")])
    assert stat_nan == 0.0
    assert p_nan == 1.0

    stat_valid, p_valid = compute_ks([1.0, 2.0, float("nan")], [1.0, 2.0])
    assert stat_valid == 0.0
    assert p_valid == 1.0


def test_live_prediction_buffer_is_bounded_and_drops_pii():
    buf = LivePredictionBuffer(monitored_features=["V258", "V70"], max_size=3)
    for i in range(5):
        buf.record({"V258": float(i), "V70": 1.0, "card1": 9999, "P_emaildomain": "a@b.com"}, 0.1 * i)

    rows, scores = buf.snapshot()
    assert len(rows) == 3
    assert len(scores) == 3
    assert [r["V258"] for r in rows] == [2.0, 3.0, 4.0]
    assert "card1" not in rows[0]
    assert "P_emaildomain" not in rows[0]
