"""Aggregate evaluation only."""

import json
from pathlib import Path
from fastapi import FastAPI, HTTPException

app = FastAPI(title="FormCheck season evaluation")
REPORT = Path(__file__).resolve().parents[1] / "results.json"


@app.get("/results")
def results():
    return json.loads(REPORT.read_text(encoding="utf-8"))


@app.post("/predict", deprecated=True)
def retired():
    raise HTTPException(
        410, "The historical target was a match loss. See GET /results."
    )
