# Fraud Detection Monitoring Dashboard

Streamlit dashboard for live system health, feature/score drift (PSI + KS), Prometheus metrics, and synthetic traffic simulation.

## Requirements
- Separate from the FastAPI container (`dashboard/requirements.txt` does **not** alter `src/api/requirements.txt` or `Dockerfile`).
- Reads `API_URL` (default `http://127.0.0.1:8080`) and `THRESHOLD` (default `0.63`).
- **Important:** Keep the dashboard `THRESHOLD` environment variable matched to the API's `THRESHOLD` (`0.63` by default) so the displayed threshold and fraud-rate calculation align with `/predict` alerts.

## Run Locally on Windows (PowerShell)

1. Start the API (either via Kubernetes port-forward or locally with Uvicorn):

   ```powershell
   # Option 1: Against the Minikube Kubernetes cluster (recommended)
   minikube start
   kubectl port-forward svc/fraud-api-service 8080:8000
   ```

   Or locally without Kubernetes:
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8080
   ```

2. In a second PowerShell terminal, install dashboard dependencies (if not already in `venv/`) and launch Streamlit from the repository root:

   ```powershell
   .\venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
   $env:API_URL = "http://127.0.0.1:8080"
   $env:THRESHOLD = "0.63"
   .\venv\Scripts\python.exe -m streamlit run dashboard\app.py
   ```

3. Open `http://localhost:8501` in your browser:
   - Click **Send normal traffic** to verify all features stay in `OK` (`PSI < 0.10`).
   - Adjust the **Feature shift multiplier** slider (e.g., `5.0`) and click **Send shifted traffic** to watch PSI cross `0.10` (Watch) and `0.20` (Alert), triggering the `ALERT` badge.
