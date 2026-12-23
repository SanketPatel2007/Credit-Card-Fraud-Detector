from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fraud_model.joblib"
saved = joblib.load(MODEL_PATH)
model = saved["model"]
threshold = float(saved["threshold"])

app = FastAPI(title="Credit Card Fraud Detector")


class Transaction(BaseModel):
    Time: float = Field(ge=0)
    Amount: float = Field(ge=0)
    V: list[float] = Field(min_length=28, max_length=28)


def decide(prob, threshold):
    return prob >= threshold


@app.post("/score")
def score(tx: Transaction):
    row = {"Time": tx.Time}
    for i, v in enumerate(tx.V, start=1):
        row[f"V{i}"] = v
    row["Amount"] = tx.Amount

    prob = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
    return {
        "fraud_probability": round(prob, 4),
        "alert": decide(prob, threshold),
        "threshold": round(threshold, 4),
    }
