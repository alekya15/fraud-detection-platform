# Feature & Score Drift Demo

## Why PSI Thresholds Are Set at `0.10` (Watch) and `0.20` (Alert)
- **PSI < 0.10 (`ok`):** Minor or negligible shift; distribution matches training data.
- **0.10 <= PSI < 0.20 (`watch`):** Moderate shift; investigate feature pipeline or segment changes.
- **PSI >= 0.20 (`alert`):** Significant distribution shift; model accuracy may degrade and retraining/investigation is warranted.

> **Architecture Note (Per-Pod Buffer):** Drift is computed inside each API pod using a bounded in-memory ring buffer (`DRIFT_WINDOW_SIZE=500`). In a multi-replica production cluster, predictions and feature histograms would be aggregated across pods (e.g., via Kafka/Prometheus histogram scraping or a shared monitoring store) rather than evaluated per pod.

## Demo Run Summary
- **Phase 1 (Normal Traffic):** `200` real sample transactions -> `max_psi = 0.0760`, `n_watch = 0`, `n_alert = 0`.
- **Phase 2 (Shifted Traffic):** Sent `500` transactions with shifted `V258 (+5)`, `V70 (+3)`, `V201 (+5)`, and `C8 (+15)` -> `max_psi = 13.5622`, `n_watch = 0`, `n_alert = 4`.

### Shifted Features Comparison
| Feature | Normal PSI (Status) | Shifted PSI (Status) | Shifted KS Stat | Shifted KS p-value |
|---|---:|---:|---:|---:|
| `V258` | 0.0012 (`ok`) | 13.5622 (`alert`) | 0.8740 | 0.00e+00 |
| `V70` | 0.0164 (`ok`) | 8.8658 (`alert`) | 0.7720 | 0.00e+00 |
| `V201` | 0.0004 (`ok`) | 0.7623 (`alert`) | 0.8130 | 0.00e+00 |
| `C8` | 0.0061 (`ok`) | 11.3254 (`alert`) | 0.7590 | 0.00e+00 |
| `fraud_probability` (score) | 0.0151 (`ok`) | 0.0825 (`ok`) | 0.0910 | 7.82e-03 |
