# Screen-Recorded Demo Script (3–4 Minutes)

Goal: Walk an interviewer or hiring manager through the full platform live — API serving, streaming architecture, Kubernetes autoscaling, drift detection, and CI/CD.

## Pre-Recording Checklist (30 seconds before hitting Record)
1. Confirm `minikube start` is running and pods are healthy:
   ```powershell
   kubectl get pods -l app=fraud-api
   kubectl get hpa
   ```
2. Terminal 1: Start port-forward to the Kubernetes service:
   ```powershell
   kubectl port-forward svc/fraud-api-service 8080:8000
   ```
3. Terminal 2: Launch the Streamlit dashboard:
   ```powershell
   $env:API_URL = "http://127.0.0.1:8080"
   $env:THRESHOLD = "0.63"
   .\venv\Scripts\python.exe -m streamlit run dashboard\app.py
   ```
4. Browser tabs open side-by-side:
   - Tab 1: `http://localhost:8501` (Streamlit Dashboard)
   - Tab 2: `http://127.0.0.1:8080/docs` (FastAPI Swagger UI)
   - Tab 3: GitHub repo Actions tab (`https://github.com/alekya15/fraud-detection-platform/actions`)

---

## Talking Points & Timing

### 0:00 – 0:45 | Problem & Architecture Overview
- **Show:** `README.md` Mermaid diagram in VS Code or GitHub.
- **Say:**
  > "This is a real-time payment fraud detection platform built on the IEEE-CIS Fraud Detection dataset with 479 features. Rather than stopping at a notebook, I built the full serving, streaming, containerization, Kubernetes, CI/CD, and monitoring stack.
  > I benchmarked an XGBoost model against a sequence-based PyTorch LSTM: XGBoost reached 0.6777 PR-AUC versus 0.3265 on the LSTM, so I serve XGBoost behind FastAPI in a slim 733 MB CPU-only Docker container."

### 0:45 – 1:30 | Kubernetes Deployment, Health Probes, & Live API
- **Show:** Terminal running `kubectl get pods`, `kubectl get hpa`, and FastAPI `/docs` (`GET /health` returning `{"status":"ok","n_features":479}`).
- **Say:**
  > "The API runs on Kubernetes with two replicas, readiness and liveness probes on `/health` so traffic never hits a pod while the model is still loading, and an HPA targeting 60% CPU utilization between 2 and 5 pods backed by `metrics-server`.
  > In `src/api/main.py`, I replaced the naive 0.50 decision threshold with 0.63, chosen from a 10:1 missed-fraud to false-alarm cost matrix on the 118k-row validation set, and exposed it via an environment variable."

### 1:30 – 2:45 | Live Monitoring & Drift Detection Demo (Core Visual)
- **Show:** Tab 1 (`http://localhost:8501` Streamlit Dashboard).
- **Action 1:** Click **Send normal traffic** (`100` requests). Point out:
  - System status cards (`API status: OK`, `479` features, `0.63` threshold).
  - Drift badge stays **`OK`**, with all 20 monitored features below the `0.10` Watch line.
  - Live Prometheus `/metrics` section updating request count, p50/p95 latency, and fraud probability histogram.
- **Action 2:** Keep **Feature shift multiplier** at `5.0`, click **Send shifted traffic**. Wait ~3 seconds and point out:
  - Drift badge flips to **`ALERT`** and the PSI bars for `V258`, `V294`, `C8`, and `V70` cross both the `0.10` Watch and `0.20` Alert lines.
- **Say:**
  > "The simulator samples synthetic payloads directly from `models/reference_distribution.json` — no raw CSV data is ever shipped in the container or repo. On normal traffic, PSI stays under 0.10 (`OK`). When I inject shifted traffic, PSI jumps past 0.20 (`ALERT`) and updates Prometheus gauges on `/metrics`."

### 2:45 – 3:30 | Streaming, CI/CD, & Honest Engineering Trade-offs
- **Show:** Tab 3 (GitHub Actions green workflow run) and briefly `src/streaming/consumer.py`.
- **Say:**
  > "For streaming, `producer.py` sends events through Redpanda and `consumer.py` tracks live per-card transaction velocity in Redis before calling `/predict`. Every push runs `ruff`, `pytest` — including a training–serving preprocessing parity test — and pushes a CPU-only image to GHCR.
  > Two real production gaps I documented are: first, calling `/predict` directly skips Redis so `card1_txn_count` defaults to 0 (training–serving skew); second, the drift window is an in-memory per-pod ring buffer, which I would centralize across replicas in a cloud deployment. Thanks for watching!"
