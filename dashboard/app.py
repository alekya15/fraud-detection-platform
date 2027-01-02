"""Streamlit Monitoring & Drift Dashboard for the Real-Time Fraud Detection Platform."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from dashboard.helpers import (
    PSI_ALERT_THRESHOLD,
    PSI_WATCH_THRESHOLD,
    fetch_api_state,
    load_reference_distribution,
    send_simulated_batch,
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8080")
THRESHOLD = float(os.getenv("THRESHOLD", "0.63"))

st.set_page_config(
    page_title="Fraud Detection Monitoring Dashboard",
    page_icon=":material/monitoring:",
    layout="wide",
)

BADGE_STYLE = {
    "OK": ":green-badge[:material/check_circle: OK]",
    "WATCH": ":orange-badge[:material/warning: WATCH]",
    "ALERT": ":red-badge[:material/error: ALERT]",
}


@st.cache_resource
def get_reference() -> dict:
    return load_reference_distribution()


with st.sidebar:
    st.header("Connection & Controls")
    api_url = st.text_input("API URL", value=API_URL, key="api_url")
    auto_refresh = st.toggle("Auto-refresh (5s)", value=False, key="auto_refresh")
    st.caption(f"Configured decision threshold: `{THRESHOLD:.2f}` (must match API `THRESHOLD`).")

    st.divider()
    st.subheader("Traffic Simulator")
    st.caption(
        "Samples synthetic transactions from `models/reference_distribution.json` "
        "(zero raw CSV rows used)."
    )
    batch_size = st.slider(
        "Requests per burst",
        min_value=10,
        max_value=200,
        value=100,
        step=10,
        key="batch_size",
    )
    shift_amount = st.slider(
        "Feature shift multiplier (for shifted traffic)",
        min_value=0.0,
        max_value=10.0,
        value=5.0,
        step=0.5,
        key="shift_amount",
    )

    reference = get_reference()
    if st.button(
        "Send normal traffic",
        icon=":material/play_arrow:",
        width="stretch",
        key="btn_normal",
    ):
        with st.spinner("Sending normal transactions..."):
            st.session_state["last_sim"] = send_simulated_batch(
                api_url, reference, n_requests=batch_size, shift_factor=0.0
            )
    if st.button(
        "Send shifted traffic",
        icon=":material/trending_up:",
        type="primary",
        width="stretch",
        key="btn_shifted",
    ):
        with st.spinner("Sending shifted transactions..."):
            st.session_state["last_sim"] = send_simulated_batch(
                api_url, reference, n_requests=batch_size, shift_factor=shift_amount
            )

    last_sim = st.session_state.get("last_sim")
    if last_sim:
        if last_sim["ok"]:
            st.success(
                f"Sent {last_sim['sent']} requests "
                f"(avg prob {last_sim['avg_probability']:.3f}, flagged {last_sim['flagged']})."
            )
        else:
            st.error(last_sim["error"])

st.title("Real-time Fraud Detection Monitoring", icon=":material/monitoring:", anchor=False)
st.caption(
    "Live inference health, feature drift (PSI & KS), Prometheus metrics, "
    "and synthetic traffic simulator."
)


def _render_dashboard_body() -> None:
    state = fetch_api_state(api_url, threshold=THRESHOLD)
    if not state["ok"]:
        st.error(state["error"], title="API unreachable", icon=":material/cloud_off:")
        return

    health = state["health"]
    drift = state["drift"]
    metrics = state["metrics"]

    # (a) System Status
    st.subheader("System status")
    with st.container(horizontal=True):
        st.metric("API status", str(health.get("status", "unknown")).upper(), border=True)
        st.metric("Model features", str(health.get("n_features", 0)), border=True)
        st.metric("Decision threshold", f"{THRESHOLD:.2f}", border=True)
        st.metric("Drift buffer samples", f"{drift['n_samples']}", border=True)

    # (b) Drift Status
    badge = drift["badge"]
    st.subheader(f"Feature & score drift  {BADGE_STYLE[badge]}")
    drift_rows = list(drift["features"])
    score_drift = drift.get("score_drift")
    score_note = (
        f" · Score PSI: `{score_drift['psi']:.4f}`" if score_drift else ""
    )
    st.caption(
        f"Max feature PSI: `{drift['max_psi']:.4f}` · Watch (`>= {PSI_WATCH_THRESHOLD}`): "
        f"`{drift['n_watch']}` · Alert (`>= {PSI_ALERT_THRESHOLD}`): `{drift['n_alert']}`"
        f"{score_note} · Note: computed per API pod from its in-memory window."
    )

    if drift["n_samples"] == 0 or not drift_rows:
        st.info("No live predictions in the buffer yet. Send traffic from the sidebar to compute drift.")
    else:
        df_drift = pd.DataFrame(drift_rows)
        df_drift["psi_display"] = df_drift["psi"].round(4)

        with st.card("Population Stability Index (PSI) by feature", icon=":material/bar_chart:"):
            st.echarts_chart(
                {
                    "tooltip": {
                        "trigger": "axis",
                        "axisPointer": {"type": "shadow"},
                    },
                    "grid": {"left": 110, "right": 30, "top": 24, "bottom": 36},
                    "dataset": {"source": df_drift.sort_values("psi", ascending=True)},
                    "xAxis": {"type": "value", "name": "PSI", "min": 0},
                    "yAxis": {"type": "category", "axisLabel": {"interval": 0}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "PSI",
                            "encode": {"x": "psi_display", "y": "feature"},
                            "markLine": {
                                "symbol": "none",
                                "data": [
                                    {
                                        "xAxis": PSI_WATCH_THRESHOLD,
                                        "name": "Watch (0.10)",
                                        "lineStyle": {"color": "#f59e0b", "type": "dashed"},
                                        "label": {"formatter": "Watch 0.10"},
                                    },
                                    {
                                        "xAxis": PSI_ALERT_THRESHOLD,
                                        "name": "Alert (0.20)",
                                        "lineStyle": {"color": "#ef4444", "type": "solid"},
                                        "label": {"formatter": "Alert 0.20"},
                                    },
                                ],
                            },
                        }
                    ],
                },
                height=520,
                key="psi_chart",
                alt=(
                    f"Horizontal bar chart of feature PSI values; current status is {badge} "
                    f"with max PSI {drift['max_psi']:.3f}"
                ),
            )

        with st.expander("Detailed PSI & KS table", expanded=False):
            table_rows = list(drift_rows)
            if score_drift:
                table_rows.insert(
                    0,
                    {
                        "feature": "fraud_probability (score)",
                        "psi": float(score_drift["psi"]),
                        "status": str(score_drift["status"]).upper(),
                        "ks_stat": float(score_drift["ks_stat"]),
                        "ks_pvalue": float(score_drift["ks_pvalue"]),
                        "missing_rate": 0.0,
                    },
                )
            st.dataframe(
                pd.DataFrame(table_rows)[
                    ["feature", "status", "psi", "ks_stat", "ks_pvalue", "missing_rate"]
                ],
                hide_index=True,
                alt="Per-feature PSI and Kolmogorov-Smirnov drift metrics",
            )

    # (c) Live Metrics from /metrics
    st.subheader("Live API metrics (Prometheus /metrics)")
    p50_str = f"{metrics['latency_p50_ms']:.2f} ms" if metrics["latency_p50_ms"] is not None else "n/a"
    p95_str = f"{metrics['latency_p95_ms']:.2f} ms" if metrics["latency_p95_ms"] is not None else "n/a"
    fraud_rate_str = (
        f"{metrics['fraud_rate'] * 100:.2f}%" if metrics["fraud_rate"] is not None else "n/a"
    )

    with st.container(horizontal=True):
        st.metric("Total requests", f"{metrics['total_requests']:,}", border=True)
        st.metric("Predictions (/predict)", f"{metrics['predict_requests']:,}", border=True)
        st.metric("Latency p50", p50_str, border=True)
        st.metric("Latency p95", p95_str, border=True)
        st.metric(f"Fraud rate (>= {THRESHOLD:.2f})", fraud_rate_str, border=True)

    score_bins = metrics["score_bins"]
    if score_bins and metrics["prediction_count"] > 0:
        df_scores = pd.DataFrame(score_bins)
        with st.card("Fraud probability histogram", icon=":material/analytics:"):
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": df_scores},
                    "xAxis": {"type": "category", "name": "Probability bucket"},
                    "yAxis": {"type": "value", "name": "Count"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Predictions",
                            "encode": {"x": "bucket", "y": "count"},
                        }
                    ],
                },
                height=300,
                key="prob_hist_chart",
                alt=f"Histogram of {metrics['prediction_count']} predicted fraud probabilities",
            )
    else:
        st.info("No prediction probability samples recorded on /metrics yet.")


if auto_refresh:

    @st.fragment(run_every="5s")
    def auto_refresh_section() -> None:
        _render_dashboard_body()

    auto_refresh_section()
else:
    _render_dashboard_body()
