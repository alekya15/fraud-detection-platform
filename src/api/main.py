import json
from pathlib import Path

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

app = FastAPI(title="Fraud Detection API")

# Load everything once, at startup
model = xgb.XGBClassifier()
model.load_model(str(MODELS_DIR / "xgboost_fraud_model.json"))

with open(MODELS_DIR / "feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)

with open(MODELS_DIR / "preprocessing_artifacts.json") as f:
    ARTIFACTS = json.load(f)

HIGH_CARD_FREQ_MAPS = ARTIFACTS["high_card_freq_maps"]
LOW_CARD_COLS = ARTIFACTS["low_card_cols"]
HIGH_CARD_COLS = ARTIFACTS["high_card_cols"]
CARD1_AMT_MEAN = ARTIFACTS["card1_amt_mean"]
CARD1_AMT_STD = ARTIFACTS["card1_amt_std"]

THRESHOLD = 0.5


class RawTransaction(BaseModel):
    # Accepts any raw transaction fields as a flat dict, e.g.
    # {"TransactionAmt": 250.0, "card1": 4663, "ProductCD": "W", ...}
    fields: dict


def preprocess(raw: dict) -> pd.DataFrame:
    row = dict(raw)  # work on a copy

    # 1. Frequency-encode high-cardinality columns
    for col in HIGH_CARD_COLS:
        value = str(row.get(col))
        freq_map = HIGH_CARD_FREQ_MAPS.get(col, {})
        row[f"{col}_freq"] = freq_map.get(value, 0.0)  # unseen category -> 0
        row.pop(col, None)

    # 2. amt_zscore, using this card's training-time mean/std
    card1 = str(row.get("card1"))
    amt = row.get("TransactionAmt")
    mean = CARD1_AMT_MEAN.get(card1)
    std = CARD1_AMT_STD.get(card1)
    if amt is not None and mean is not None and std:
        row["amt_zscore"] = (amt - mean) / (std + 1e-6)
    else:
        row["amt_zscore"] = 0.0  # unseen card or missing amount -> treat as average

    # 3. card1_txn_count: not knowable from a single incoming transaction
    #    without a live data store, so default to 0 for now (documented gap)
    row.setdefault("card1_txn_count", 0)

    # 4. One-hot encode low-cardinality columns
    df_row = pd.DataFrame([row])
    present_low_card = [c for c in LOW_CARD_COLS if c in df_row.columns]
    df_row = pd.get_dummies(df_row, columns=present_low_card, dummy_na=True)

    # 5. Align to the exact training column order; anything missing becomes NaN
    df_row = df_row.reindex(columns=FEATURE_COLUMNS).astype("float32")
    return df_row


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(FEATURE_COLUMNS)}


@app.post("/predict")
def predict(txn: RawTransaction):
    row = preprocess(txn.fields)
    prob = float(model.predict_proba(row)[0, 1])
    return {"fraud_probability": prob, "is_fraud": prob >= THRESHOLD}