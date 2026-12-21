"""Offline script to build the training reference distribution and validation threshold analysis.

Reproduces the exact preprocessing and stratified 80/20 split from
notebooks/01_eda.ipynb using data/train_transaction.csv and data/train_identity.csv,
then outputs:
  1. models/reference_distribution.json  (top 20 features + model score distribution)
  2. docs/threshold_analysis.png         (precision-recall & cost curve on validation set)
  3. docs/threshold_analysis.md          (cost-matrix reasoning & threshold comparison)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

FN_COST = 10.0  # Missed fraud costs ~10x a false alarm
FP_COST = 1.0   # Manual review / customer friction for a false alarm
N_BINS = 10


def load_and_preprocess() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load raw CSVs and apply the exact notebook preprocessing pipeline."""
    transaction = pd.read_csv(DATA_DIR / "train_transaction.csv")
    identity = pd.read_csv(DATA_DIR / "train_identity.csv")
    df = transaction.merge(identity, on="TransactionID", how="left")

    missing = df.isnull().mean() * 100
    cols_to_drop = missing[missing > 90].index.tolist()
    df_clean = df.drop(columns=cols_to_drop)

    categorical_cols = df_clean.select_dtypes(include=["object", "str"]).columns.tolist()
    cardinality = df_clean[categorical_cols].nunique()
    high_card_cols = cardinality[cardinality > 50].index.tolist()
    low_card_cols = [c for c in categorical_cols if c not in high_card_cols]

    freq_frames = {}
    for col in high_card_cols:
        freq = df_clean[col].value_counts(normalize=True)
        freq_frames[col + "_freq"] = df_clean[col].map(freq)
    if freq_frames:
        df_clean = pd.concat([df_clean, pd.DataFrame(freq_frames, index=df_clean.index)], axis=1)

    df_encoded = pd.get_dummies(df_clean, columns=low_card_cols, dummy_na=True)
    df_encoded = df_encoded.drop(columns=high_card_cols)

    df_encoded["card1_txn_count"] = df_encoded.groupby("card1")["TransactionID"].transform("count")
    card_amt_mean = df_encoded.groupby("card1")["TransactionAmt"].transform("mean")
    card_amt_std = df_encoded.groupby("card1")["TransactionAmt"].transform("std")
    df_encoded["amt_zscore"] = ((df_encoded["TransactionAmt"] - card_amt_mean) / (card_amt_std + 1e-6)).fillna(0)

    feature_columns = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    X = df_encoded[feature_columns].astype("float32")
    y = df_encoded["isFraud"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_val, y_train, y_val


def summarize_series(values: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Build compact histogram bin edges and proportions without storing raw rows."""
    is_missing = np.isnan(values)
    missing_rate = float(is_missing.mean())
    valid = values[~is_missing]

    unique_vals = np.unique(valid)
    if len(unique_vals) <= 2 and set(unique_vals.tolist()).issubset({0.0, 1.0}):
        bin_edges = [-0.5, 0.5, 1.5]
        counts, _ = np.histogram(valid, bins=bin_edges)
        proportions = (counts / max(len(valid), 1)).tolist()
        return {
            "feature_type": "binary",
            "bin_edges": [float(x) for x in bin_edges],
            "bin_proportions": [round(float(p), 6) for p in proportions],
            "missing_rate": round(missing_rate, 6),
            "mean": round(float(valid.mean()), 6) if len(valid) else 0.0,
            "std": round(float(valid.std()), 6) if len(valid) else 0.0,
        }

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.unique(np.quantile(valid, quantiles))
    if len(bin_edges) < 2:
        v = float(valid[0]) if len(valid) else 0.0
        bin_edges = np.array([v - 0.5, v + 0.5])

    counts, _ = np.histogram(valid, bins=bin_edges)
    proportions = (counts / max(len(valid), 1)).tolist()
    return {
        "feature_type": "continuous",
        "bin_edges": [round(float(x), 6) for x in bin_edges],
        "bin_proportions": [round(float(p), 6) for p in proportions],
        "missing_rate": round(missing_rate, 6),
        "mean": round(float(valid.mean()), 6) if len(valid) else 0.0,
        "std": round(float(valid.std()), 6) if len(valid) else 0.0,
    }


def build_reference_distribution(
    model: xgb.XGBClassifier, X_train: pd.DataFrame, train_probs: np.ndarray
) -> dict:
    """Create models/reference_distribution.json from training split."""
    feature_columns = list(X_train.columns)
    importances = sorted(
        zip(feature_columns, model.feature_importances_),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    top_20 = importances[:20]

    features_summary = {}
    for feat, imp in top_20:
        summary = summarize_series(X_train[feat].to_numpy(dtype=np.float64))
        summary["importance"] = round(float(imp), 6)
        features_summary[feat] = summary

    score_summary = summarize_series(train_probs.astype(np.float64), n_bins=10)
    reference = {
        "metadata": {
            "n_train_rows": len(X_train),
            "n_monitored_features": len(features_summary),
            "n_bins": N_BINS,
            "note": "Aggregated training-set histogram summaries only; no raw rows.",
        },
        "score_distribution": score_summary,
        "features": features_summary,
    }
    out_path = MODELS_DIR / "reference_distribution.json"
    out_path.write_text(json.dumps(reference, indent=2) + "\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return reference


def run_threshold_analysis(y_val: pd.Series, val_probs: np.ndarray) -> None:
    """Evaluate precision-recall and cost-optimal threshold on validation set."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    y_true = y_val.to_numpy()
    pr_auc = average_precision_score(y_true, val_probs)
    precision, recall, _pr_thresholds = precision_recall_curve(y_true, val_probs)

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in grid:
        y_pred = (val_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total_cost = FN_COST * fn + FP_COST * fp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "threshold": float(t),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "total_cost": float(total_cost),
                "cost_per_1k": float(total_cost / len(y_true) * 1000.0),
            }
        )

    df_res = pd.DataFrame(rows)
    best = df_res.loc[df_res["total_cost"].idxmin()]
    baseline = df_res.loc[(df_res["threshold"] - 0.50).abs().idxmin()]

    # Plot Precision-Recall curve + Expected Cost vs Threshold
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(recall, precision, color="#1f77b4", lw=2, label=f"XGBoost (PR-AUC = {pr_auc:.4f})")
    axes[0].scatter(
        [baseline["recall"]],
        [baseline["precision"]],
        color="gray",
        s=80,
        zorder=5,
        label=f"Old threshold = 0.50 (P={baseline['precision']:.2f}, R={baseline['recall']:.2f})",
    )
    axes[0].scatter(
        [best["recall"]],
        [best["precision"]],
        color="#d62728",
        s=90,
        zorder=6,
        label=f"Cost-optimal = {best['threshold']:.2f} (P={best['precision']:.2f}, R={best['recall']:.2f})",
    )
    axes[0].set_xlabel("Recall (Fraud Caught)")
    axes[0].set_ylabel("Precision (Alert Accuracy)")
    axes[0].set_title("Validation Precision-Recall Curve")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df_res["threshold"], df_res["cost_per_1k"], color="#2ca02c", lw=2)
    axes[1].axvline(0.50, color="gray", linestyle="--", label=f"0.50 baseline ({baseline['cost_per_1k']:.1f}/1k)")
    axes[1].axvline(
        best["threshold"],
        color="#d62728",
        linestyle="-",
        label=f"Optimal {best['threshold']:.2f} ({best['cost_per_1k']:.1f}/1k)",
    )
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Expected Cost per 1,000 Txns (FN=10, FP=1)")
    axes[1].set_title("Cost Matrix Optimization (FN Cost = 10x FP Cost)")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = DOCS_DIR / "threshold_analysis.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    sample_thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, float(best["threshold"]), 0.80]
    seen = set()
    table_rows = []
    for t_val in sorted(sample_thresholds):
        key = round(t_val, 2)
        if key in seen:
            continue
        seen.add(key)
        r = df_res.loc[(df_res["threshold"] - key).abs().idxmin()]
        marker = " **(optimal)**" if abs(r["threshold"] - best["threshold"]) < 1e-6 else ""
        table_rows.append(
            f"| {r['threshold']:.2f}{marker} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} | {int(r['fp']):,} | {int(r['fn']):,} | {r['cost_per_1k']:.2f} |"
        )

    md = f"""# Decision Threshold Analysis

## Why We Replaced Hardcoded `0.50`
The API originally flagged fraud whenever `fraud_probability >= 0.50`. However, fraud detection has **asymmetric error costs** and heavy class imbalance (3.50% fraud in the dataset, trained with `scale_pos_weight = 27.58`, which shifts predicted probabilities upward relative to calibrated base rates):
- **False Negative (FN — missed fraud):** We lose the fraudulent transaction amount / chargeback liability.
- **False Positive (FP — false alarm):** A legitimate transaction gets stepped-up verification or brief manual review.

## Cost Matrix Assumption
We model a simple, transparent cost matrix:
- `Cost(FN) = 10` (a missed fraud costs roughly **10x** a false alarm)
- `Cost(FP) = 1` (false alarm friction / review cost)
- `Cost(TP) = 0`, `Cost(TN) = 0`

$$\\text{{Total Cost}} = 10 \\times \\text{{FN}} + 1 \\times \\text{{FP}}$$

*(Assumption note: in real production banking, `FN` and `FP` costs vary by transaction dollar amount and customer churn value; `10:1` is a clean baseline ratio for portfolio tuning.)*

## Validation Results (`N = {len(y_true):,}`, `PR-AUC = {pr_auc:.4f}`)

![Precision-Recall and Cost Optimization](threshold_analysis.png)

| Threshold | Precision | Recall | F1 | False Positives | Missed Frauds (FN) | Cost / 1k Txns |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

## Decision
- **Baseline (`0.50`):** Precision `{baseline['precision']:.3f}`, Recall `{baseline['recall']:.3f}`, Cost `{baseline['cost_per_1k']:.2f}` per 1,000 transactions (`{int(baseline['fn']):,}` missed frauds, `{int(baseline['fp']):,}` false alarms).
- **Selected Default (`{best['threshold']:.2f}`):** Minimizes total cost on the validation split — Precision `{best['precision']:.3f}`, Recall `{best['recall']:.3f}`, Cost `{best['cost_per_1k']:.2f}` per 1,000 transactions (`{int(best['fn']):,}` missed frauds, `{int(best['fp']):,}` false alarms).
- **Configurability:** `src/api/main.py` reads `THRESHOLD` from the `THRESHOLD` environment variable (defaulting to `{best['threshold']:.2f}`), so operations teams can tighten or relax alerting without rebuilding the container.
"""
    md_path = DOCS_DIR / "threshold_analysis.md"
    md_path.write_text(md)
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Baseline (0.50): P={baseline['precision']:.4f}, R={baseline['recall']:.4f}, cost/1k={baseline['cost_per_1k']:.2f}")
    print(f"Optimal ({best['threshold']:.2f}): P={best['precision']:.4f}, R={best['recall']:.4f}, cost/1k={best['cost_per_1k']:.2f}")


def main() -> None:
    X_train, X_val, _, y_val = load_and_preprocess()
    model = xgb.XGBClassifier()
    model.load_model(str(MODELS_DIR / "xgboost_fraud_model.json"))

    train_probs = model.predict_proba(X_train)[:, 1]
    val_probs = model.predict_proba(X_val)[:, 1]

    build_reference_distribution(model, X_train, train_probs)
    run_threshold_analysis(y_val, val_probs)


if __name__ == "__main__":
    main()
