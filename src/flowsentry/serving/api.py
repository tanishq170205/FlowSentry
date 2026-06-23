from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from flowsentry.config import Settings
from flowsentry.serving.engine import RiskEngine


class TransactionRequest(BaseModel):
    transaction_id: str
    src: str
    dst: str
    timestamp: int = Field(default_factory=lambda: int(time.time()))
    amount: float = Field(ge=0)
    merchant_category: str = "PAYMENT"
    device_type: str = "unknown"
    velocity_count_1h: float = 0
    velocity_count_6h: float = 0
    velocity_count_24h: float = 0
    velocity_sum_1h: float = 0
    velocity_sum_6h: float = 0
    velocity_sum_24h: float = 0
    time_gap: float = 2_592_000
    amount_to_7d_avg: float = 1
    amount_to_30d_avg: float = 1
    degree: float = 0
    cluster_coefficient: float = 0
    hour: int = Field(default=0, ge=0, le=23)
    day_of_week: int = Field(default=0, ge=0, le=6)


class FeedbackRequest(BaseModel):
    transaction_id: str
    verdict: Literal["true_positive", "false_positive"]
    analyst: str = "anonymous"


settings = Settings.load(os.environ.get("FLOWSENTRY_CONFIG", "config.yaml"))
engine = RiskEngine(settings)
app = FastAPI(title="FlowSentry", version="1.0.0")


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model_loaded": engine.loaded, "events_seen": len(engine.events)}


@app.post("/predict")
def predict(payload: TransactionRequest, fast_mode: bool = True) -> dict[str, object]:
    result = engine.predict(payload.model_dump(), fast_mode=fast_mode)
    if settings.shadow_mode:
        result["shadow"] = {"enabled": True, "candidate_risk_score": result["risk_score"]}
    return result


@app.get("/flagged")
def flagged(limit: int = 50) -> list[dict[str, object]]:
    return [event for event in list(engine.events)[: min(limit, 50)] if event["label"] == 1]


@app.post("/feedback")
def feedback(payload: FeedbackRequest) -> dict[str, object]:
    path = Path(settings.data.feedback_dir) / "analyst_feedback.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["transaction_id", "verdict", "analyst", "created_at"])
        if not exists:
            writer.writeheader()
        writer.writerow({**payload.model_dump(), "created_at": int(time.time())})
    return {"accepted": True, "path": str(path)}

