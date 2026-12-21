# Decision Threshold Analysis

## Why We Replaced Hardcoded `0.50`
The API originally flagged fraud whenever `fraud_probability >= 0.50`. However, fraud detection has **asymmetric error costs** and heavy class imbalance (3.50% fraud in the dataset, trained with `scale_pos_weight = 27.58`, which shifts predicted probabilities upward relative to calibrated base rates):
- **False Negative (FN — missed fraud):** We lose the fraudulent transaction amount / chargeback liability.
- **False Positive (FP — false alarm):** A legitimate transaction gets stepped-up verification or brief manual review.

## Cost Matrix Assumption
We model a simple, transparent cost matrix:
- `Cost(FN) = 10` (a missed fraud costs roughly **10x** a false alarm)
- `Cost(FP) = 1` (false alarm friction / review cost)
- `Cost(TP) = 0`, `Cost(TN) = 0`

$$\text{Total Cost} = 10 \times \text{FN} + 1 \times \text{FP}$$

*(Assumption note: in real production banking, `FN` and `FP` costs vary by transaction dollar amount and customer churn value; `10:1` is a clean baseline ratio for portfolio tuning.)*

## Validation Results (`N = 118,108`, `PR-AUC = 0.6777`)

![Precision-Recall and Cost Optimization](threshold_analysis.png)

| Threshold | Precision | Recall | F1 | False Positives | Missed Frauds (FN) | Cost / 1k Txns |
|---|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.092 | 0.954 | 0.168 | 38,777 | 189 | 344.32 |
| 0.30 | 0.141 | 0.908 | 0.244 | 22,923 | 380 | 226.26 |
| 0.40 | 0.196 | 0.863 | 0.319 | 14,630 | 566 | 171.79 |
| 0.50 | 0.266 | 0.824 | 0.402 | 9,422 | 727 | 141.33 |
| 0.60 | 0.358 | 0.769 | 0.489 | 5,702 | 954 | 129.05 |
| 0.63 **(optimal)** | 0.392 | 0.753 | 0.515 | 4,834 | 1,021 | 127.37 |
| 0.80 | 0.650 | 0.620 | 0.635 | 1,378 | 1,571 | 144.68 |

## Decision
- **Baseline (`0.50`):** Precision `0.266`, Recall `0.824`, Cost `141.33` per 1,000 transactions (`727` missed frauds, `9,422` false alarms).
- **Selected Default (`0.63`):** Minimizes total cost on the validation split — Precision `0.392`, Recall `0.753`, Cost `127.37` per 1,000 transactions (`1,021` missed frauds, `4,834` false alarms).
- **Configurability:** `src/api/main.py` reads `THRESHOLD` from the `THRESHOLD` environment variable (defaulting to `0.63`), so operations teams can tighten or relax alerting without rebuilding the container.
