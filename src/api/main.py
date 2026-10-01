import json
from pathlib import Path

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

app = FastAPI(title="Fraud Detection API")

# Load the model and its expected columns once, when the server starts
model = xgb.XGBClassifier()
model.load_model(str(MODELS_DIR / "xgboost_fraud_model.json"))

with open(MODELS_DIR / "feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)

THRESHOLD = 0.5


class Transaction(BaseModel):
    features: dict[str, float | None]


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(FEATURE_COLUMNS)}


@app.post("/predict")
def predict(txn: Transaction):
    # Build one row in the exact column order the model was trained on
    row = pd.DataFrame([txn.features]).reindex(columns=FEATURE_COLUMNS).astype("float32")
    prob = float(model.predict_proba(row)[0, 1])
    return {"fraud_probability": prob, "is_fraud": prob >= THRESHOLD}