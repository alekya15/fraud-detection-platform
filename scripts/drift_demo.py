"""Drift demo: sends normal traffic followed by deliberately shifted traffic.

Demonstrates PSI crossing the 0.1 (watch) and 0.2 (alert) thresholds and
records the report to docs/drift_demo.md.
"""

import argparse
from pathlib import Path

import pandas as pd
import requests
from fastapi.testclient import TestClient

from src.api.main import LIVE_BUFFER, app

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = ROOT_DIR / "docs"

SHIFTED_FEATURES = ("V258", "V70", "V201", "C8")


def load_sample_rows(n_rows: int = 200) -> list[dict]:
    tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
    tx["card1_txn_count"] = tx.groupby("card1")["TransactionID"].transform("count")
    tx_sample = tx.sample(n=n_rows, random_state=42)
    ident = pd.read_csv(DATA_DIR / "train_identity.csv")
    df = tx_sample.merge(ident, on="TransactionID", how="left")
    records = []
    for _, row in df.iterrows():
        cleaned = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        records.append(cleaned)
    return records


def shift_payload(raw: dict) -> dict:
    shifted = dict(raw)
    shifted["V258"] = 6.0 if shifted.get("V258") is None else float(shifted["V258"]) + 5.0
    shifted["V70"] = 4.0 if shifted.get("V70") is None else float(shifted["V70"]) + 3.0
    shifted["V201"] = 6.0 if shifted.get("V201") is None else float(shifted["V201"]) + 5.0
    shifted["C8"] = 15.0 if shifted.get("C8") is None else float(shifted["C8"]) + 15.0
    return shifted


def run_demo(base_url: str | None = None) -> str:
    rows = load_sample_rows(n_rows=200)

    if base_url:
        def post_predict(payload: dict) -> dict:
            return requests.post(f"{base_url}/predict", json={"fields": payload}, timeout=10).json()

        def get_drift() -> dict:
            return requests.get(f"{base_url}/drift", timeout=10).json()
    else:
        LIVE_BUFFER.clear()
        client = TestClient(app)

        def post_predict(payload: dict) -> dict:
            return client.post("/predict", json={"fields": payload}).json()

        def get_drift() -> dict:
            return client.get("/drift").json()

    # Phase 1: Normal traffic (200 random rows)
    for row in rows:
        post_predict(row)
    normal_report = get_drift()

    # Phase 2: Shifted traffic (flush window with 500 shifted rows)
    for _ in range(2):
        for row in rows:
            post_predict(shift_payload(row))
    for row in rows[:100]:
        post_predict(shift_payload(row))
    shifted_report = get_drift()

    lines = [
        "# Feature & Score Drift Demo",
        "",
        "## Why PSI Thresholds Are Set at `0.10` (Watch) and `0.20` (Alert)",
        "- **PSI < 0.10 (`ok`):** Minor or negligible shift; distribution matches training data.",
        "- **0.10 <= PSI < 0.20 (`watch`):** Moderate shift; investigate feature pipeline or segment changes.",
        "- **PSI >= 0.20 (`alert`):** Significant distribution shift; model accuracy may degrade and retraining/investigation is warranted.",
        "",
        "> **Architecture Note (Per-Pod Buffer):** Drift is computed inside each API pod using a bounded in-memory ring buffer (`DRIFT_WINDOW_SIZE=500`). In a multi-replica production cluster, predictions and feature histograms would be aggregated across pods (e.g., via Kafka/Prometheus histogram scraping or a shared monitoring store) rather than evaluated per pod.",
        "",
        "## Demo Run Summary",
        f"- **Phase 1 (Normal Traffic):** `{normal_report['n_samples']}` real sample transactions -> `max_psi = {normal_report['max_psi']:.4f}`, `n_watch = {normal_report['n_watch']}`, `n_alert = {normal_report['n_alert']}`.",
        f"- **Phase 2 (Shifted Traffic):** Sent `500` transactions with shifted `V258 (+5)`, `V70 (+3)`, `V201 (+5)`, and `C8 (+15)` -> `max_psi = {shifted_report['max_psi']:.4f}`, `n_watch = {shifted_report['n_watch']}`, `n_alert = {shifted_report['n_alert']}`.",
        "",
        "### Shifted Features Comparison",
        "| Feature | Normal PSI (Status) | Shifted PSI (Status) | Shifted KS Stat | Shifted KS p-value |",
        "|---|---:|---:|---:|---:|",
    ]
    for feat in SHIFTED_FEATURES:
        n_f = normal_report["features"][feat]
        s_f = shifted_report["features"][feat]
        lines.append(
            f"| `{feat}` | {n_f['psi']:.4f} (`{n_f['status']}`) | "
            f"{s_f['psi']:.4f} (`{s_f['status']}`) | {s_f['ks_stat']:.4f} | {s_f['ks_pvalue']:.2e} |"
        )

    if normal_report.get("score_drift") and shifted_report.get("score_drift"):
        ns = normal_report["score_drift"]
        ss = shifted_report["score_drift"]
        lines.append(
            f"| `fraud_probability` (score) | {ns['psi']:.4f} (`{ns['status']}`) | "
            f"{ss['psi']:.4f} (`{ss['status']}`) | {ss['ks_stat']:.4f} | {ss['ks_pvalue']:.2e} |"
        )

    output = "\n".join(lines) + "\n"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "drift_demo.md").write_text(output, encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="Optional live API base URL (e.g. http://127.0.0.1:8080)")
    args = parser.parse_args()
    run_demo(args.url)
