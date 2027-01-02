# Real-Time Fraud Detection Platform

[![CI](https://github.com/alekya15/fraud-detection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/alekya15/fraud-detection-platform/actions/workflows/ci.yml)

An end-to-end real-time payment fraud scoring and monitoring platform built on the IEEE-CIS Fraud Detection dataset (479 engineered features). It trains and evaluates XGBoost and PyTorch LSTM models, serves low-latency predictions via FastAPI in a lean CPU-only Docker container (`733 MB`), enriches live streaming transactions from Redpanda (Kafka) with per-card velocity features in Redis, scales automatically on Kubernetes (Minikube + HPA + readiness/liveness probes), monitors data/score drift using Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) tests exposed on Prometheus `/metrics`, and includes a Streamlit operations dashboard and GitHub Actions CI/CD pipeline pushing images to GHCR.

---

## Architecture

```mermaid
flowchart LR
    P["Producer (src/streaming/producer.py)"] -->|transactions topic| K["Redpanda / Kafka"]
    K --> C["Consumer (src/streaming/consumer.py)"]
    C <-->|INCR card1_txn_count| R["Redis Feature Store"]
    C -->|POST /predict| K8S["Kubernetes Service (fraud-api-service)"]

    subgraph K8s Cluster ["Minikube Cluster (HPA 2-5 pods @ 60% CPU)"]
        K8S --> API["FastAPI + XGBoost Pods (/health, /predict, /drift, /metrics)"]
        API --> BUF["Per-Pod Bounded Drift Buffer (PSI + KS vs reference_distribution.json)"]
    end

    ST["Streamlit Dashboard (dashboard/app.py)"] -->|GET /health, /drift, /metrics| K8S
    ST -->|Traffic Simulator POST /predict| K8S
```

---

## Tech Stack

- **ML & Data:** Python 3.11, XGBoost (`xgboost-cpu`), PyTorch (LSTM experiments), pandas, NumPy, scikit-learn, SciPy (`ks_2samp`)
- **API Serving:** FastAPI, Uvicorn, Pydantic, `prometheus-client`
- **Streaming & Feature Store:** Redpanda (Kafka-compatible broker), `kafka-python`, Redis (`redis:7-alpine`)
- **Containers & Orchestration:** Docker (`python:3.11-slim`), Kubernetes (Deployment with `readinessProbe`/`livenessProbe`, NodePort Service, `HorizontalPodAutoscaler` + `metrics-server` on Minikube)
- **Monitoring & UI:** PSI + KS drift detector (`src/monitoring/drift.py`), Prometheus `/metrics`, Streamlit (`dashboard/app.py`)
- **CI/CD & Quality:** GitHub Actions (`.github/workflows/ci.yml`), `ruff`, `pytest`, Docker Buildx, GitHub Container Registry (`ghcr.io`)

---

## Model & Threshold Results

Evaluated on the stratified 20% validation split (`N = 118,108` transactions, `3.50%` fraud prevalence: `4,133` fraud / `113,975` legitimate) from [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) and [docs/threshold_analysis.md](docs/threshold_analysis.md).

| Model | Features | Threshold | PR-AUC | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | Cost / 1k Txns (`FN=10, FP=1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (served)** | 479 tabular + card velocity | `0.50` | **0.6777** | 0.266 | 0.824 | 0.402 | 141.33 |
| **XGBoost (cost-optimal default)** | 479 tabular + card velocity | **`0.63`** | **0.6777** | **0.392** | **0.753** | **0.515** | **127.37** |
| LSTM v1 (unscaled) | 3 sequence features (len 5) | `0.50` | 0.0657 | 0.04 | 0.82 | 0.08 | *Not computed* |
| LSTM v1 (scaled) | 3 sequence features (len 5) | `0.50` | 0.0976 | 0.08 | 0.56 | 0.13 | *Not computed* |
| LSTM v2 (scaled) | 9 sequence features (len 5) | `0.50` | 0.3265 | 0.09 | 0.65 | 0.17 | *Not computed* |

> Note: Cost optimization (`FN = 10x FP`) was only run on the served XGBoost model; LSTM metrics come directly from [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

### Why I Made These Choices *(DRAFT — rewrite in your own words before interviews)*

- **[DRAFT] Serving XGBoost instead of LSTM:** On tabular transaction data with 479 heterogeneous features (`V*`, `C*`, categorical frequencies, one-hot flags), XGBoost achieved more than double the best LSTM's PR-AUC (`0.6777` vs `0.3265`) while needing only CPU inference (`xgboost-cpu`) and no PyTorch runtime in the serving image. Keeping PyTorch out of `src/api/requirements.txt` and switching to `xgboost-cpu` kept the production image at `733 MB` instead of multi-gigabyte GPU builds.
- **[DRAFT] Cost-optimal threshold of `0.63` instead of `0.50`:** Because the dataset is 3.5% fraud and XGBoost was trained with `scale_pos_weight = 27.58`, predicted probabilities are pushed upward relative to true base-rate odds. Evaluating a `10:1` missed-fraud-to-false-alarm cost matrix across validation thresholds showed `0.63` cuts false alarms nearly in half (`9,422` -> `4,834`) while keeping `75.3%` recall, lowering total cost from `141.33` to `127.37` per 1,000 transactions (and `THRESHOLD` is configurable via environment variable).
- **[DRAFT] Per-feature PSI (`0.10` / `0.20`) paired with KS:** PSI catches bin-level shifts against fixed training quantiles with clean operational thresholds (`0.10` watch, `0.20` alert), while the two-sample KS test avoids bin-boundary blind spots. Because KS p-values drop near zero on large samples even for small shifts, pairing KS with PSI prevents alert fatigue.

---

## Screenshots & Documentation

- [Threshold Analysis & Cost Curve](docs/threshold_analysis.md)
- [Feature & Score Drift Demo](docs/drift_demo.md)
- [Dashboard Setup Guide](dashboard/README.md)
- [3–4 Minute Screen-Recording Demo Script](docs/demo_script.md)

### Validation Precision–Recall & Cost Optimization
![Threshold Analysis](docs/threshold_analysis.png)

### Monitoring Dashboard — Normal Traffic (`OK`) vs. Shifted Traffic (`ALERT`)
| Normal Traffic (`OK`) | Shifted Traffic (`ALERT`) |
|---|---|
| ![Dashboard Normal State](docs/dashboard_normal.png) | ![Dashboard Alert State](docs/dashboard_alert.png) |

---

## Quick Start (Fresh Clone)

Works immediately on a fresh clone without downloading the Kaggle dataset (trained model artifacts and `models/reference_distribution.json` are committed).

### Prerequisites
- Python 3.11+
- Git
- Optional for containers/streaming/Kubernetes: Docker Desktop, Minikube, `kubectl`

### 1. Clone, Run Tests, and Start the API (Windows PowerShell)

```powershell
git clone https://github.com/alekya15/fraud-detection-platform.git
cd fraud-detection-platform

python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r src\api\requirements.txt -r dashboard\requirements.txt -r requirements-dev.txt

# Verify lint and tests pass
.\venv\Scripts\ruff.exe check src tests dashboard
.\venv\Scripts\python.exe -m pytest -v

# Start FastAPI locally on port 8080
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8080
```

*(On Linux/macOS, replace `.\venv\Scripts\python.exe` with `./venv/bin/python`.)*

### 2. Launch the Monitoring Dashboard (Second Terminal)

```powershell
$env:API_URL = "http://127.0.0.1:8080"
$env:THRESHOLD = "0.63"
.\venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Open `http://localhost:8501` and use the sidebar **Send normal traffic** and **Send shifted traffic** buttons to simulate traffic from `models/reference_distribution.json`.

### 3. Run via Docker & Kubernetes (Minikube)

```powershell
docker build -t fraud-api:latest .
minikube start
minikube addons enable metrics-server
minikube image load fraud-api:latest
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/hpa.yaml
kubectl rollout status deployment/fraud-api
kubectl port-forward svc/fraud-api-service 8080:8000
```

### 4. Dataset Note (Optional Offline Retraining / Streaming)

The **IEEE-CIS Fraud Detection** dataset (`train_transaction.csv`, `train_identity.csv`) is **not redistributed** in this repository and `data/*.csv` is gitignored. To re-run [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [scripts/build_monitoring_artifacts.py](scripts/build_monitoring_artifacts.py), or [src/streaming/producer.py](src/streaming/producer.py):
1. Download the dataset from Kaggle: <https://www.kaggle.com/c/ieee-fraud-detection>
2. Extract the CSV files into `data/`.
3. Start Redpanda + Redis with `docker compose up -d`, then run `src/streaming/consumer.py` and `src/streaming/producer.py`.

---

## Limitations and What I'd Do Next

1. **Random vs. Time-Based Split:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) uses a stratified random `train_test_split` rather than splitting chronologically on `TransactionDT`. In production fraud systems, a random split can leak future behavioral patterns into validation; I would switch to an out-of-time validation split (e.g., last 20% by `TransactionDT`).
2. **Per-Pod In-Memory Drift Buffer:** `LivePredictionBuffer` (`DRIFT_WINDOW_SIZE=500`) lives in each API pod's memory. When HPA scales across 2–5 pods, each pod computes drift only over its own traffic slice and loses history on restart. Next step: centralize prediction/feature logs into Kafka or a monitoring service/Prometheus histogram aggregation across replicas.
3. **Training–Serving Skew on `card1_txn_count`:** When `/predict` is called directly without [src/streaming/consumer.py](src/streaming/consumer.py) + Redis, `card1_txn_count` defaults to `0` instead of the live running count. Next step: move the Redis feature lookup inside an online feature-store client called by the serving layer (with graceful fallback and unit-tested feature definitions shared between offline training and online serving).
4. **Score Inflation from `scale_pos_weight`:** Training XGBoost with `scale_pos_weight = 27.58` improves ranking (`PR-AUC = 0.6777`) but shifts predicted probabilities upward (which is why the cost-optimal threshold is `0.63` rather than `< 0.50`). Next step: fit post-hoc probability calibration (Platt scaling or isotonic regression) on a held-out calibration split so scores represent true fraud odds.
5. **Local Minikube Only (No Cloud Deployment Yet):** Kubernetes manifests currently target local Minikube (`imagePullPolicy: Never`). Next step: deploy to a managed cloud cluster (EKS/GKE) pulling the signed image directly from `ghcr.io/alekya15/fraud-detection-platform`, backed by managed Kafka/Redis and Prometheus/Grafana alerting.
