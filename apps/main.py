import os
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()


@lru_cache(maxsize=1)
def get_model():
    path = os.getenv("FORMCHECK_MODEL")
    if not path:
        raise HTTPException(503, "No trusted model configured")
    try:
        model = joblib.load(path)
    except (OSError, ValueError, ImportError, EOFError) as exc:
        raise HTTPException(503, "Model unavailable") from exc
    if set(model.classes_) != {0, 1}:
        raise HTTPException(503, "Expected binary labels 0 and 1")
    return model


class PlayerData(BaseModel):
    injury: int = Field(ge=0, le=2)
    recovery_days: int = Field(ge=0)
    rating_before_clean: float = Field(ge=0, le=100, allow_inf_nan=False)
    age: int = Field(gt=0)
    position: int = Field(ge=0, le=3)


@app.post("/predict")
def predict(data: PlayerData):
    model = get_model()
    features = pd.DataFrame([data.model_dump()])
    positive = list(model.classes_).index(1)
    probability = float(model.predict_proba(features)[0][positive])
    return {
        "risk_prediction": int(model.predict(features)[0]),
        "risk_probability": round(probability * 100, 2),
        "recommendation": "Research only. Do not use for training or medical decisions.",
    }
