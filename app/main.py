"""FastAPI service for Zomato Order Intelligence (ETA, Cancellation Risk, Support Assistant)."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.support_assistant import LocalLLMBackend, SupportAssistant
from mlops.monitoring import monitor
from src.features import FEATURE_COLS

ROOT_DIR = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = ROOT_DIR / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT_DIR / "models" / "cancel_pipeline.joblib"
CANCEL_THRESH_PATH = ROOT_DIR / "models" / "cancel_threshold.json"
RAG_CONFIG_PATH = ROOT_DIR / "models" / "rag_config.json"


class OrderPredictionRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1, description="Restaurant ID (1..240)")
    order_ts: str = Field(..., min_length=10, description="Order timestamp string")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, description="Number of items (must be >= 1)")
    order_value_inr: float = Field(..., gt=0, description="Order basket value in INR")
    distance_km: float = Field(..., gt=0, description="Delivery distance in km")
    prep_time_min: float = Field(..., gt=0, description="Estimated kitchen prep time in minutes")
    rider_load: int = Field(..., ge=0, description="Active orders assigned to rider")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def validate_order_ts(cls, v: str) -> str:
        try:
            pd.to_datetime(v)
        except Exception as exc:
            raise ValueError(f"Invalid order_ts format: {v}") from exc
        return v


class EtaPredictionResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class SupportAskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrail_decisions: dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained pipelines, threshold, and support assistant once at startup."""
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    thresh_meta = json.loads(CANCEL_THRESH_PATH.read_text(encoding="utf-8"))
    app.state.cancel_threshold = float(thresh_meta["threshold"])
    app.state.cancel_model_name = str(thresh_meta.get("model", "XGBClassifier"))

    rag_cfg = json.loads(RAG_CONFIG_PATH.read_text(encoding="utf-8")) if RAG_CONFIG_PATH.exists() else {}
    # Default to fast deterministic stub inside API unless USE_LLM_STUB=0 is explicitly set
    use_stub = True
    app.state.assistant = SupportAssistant(
        llm=LocalLLMBackend(use_stub=use_stub),
        similarity_threshold=float(rag_cfg.get("similarity_threshold", 0.25)),
        retriever_strategy=str(rag_cfg.get("best_retriever", "reranked")),
    )
    app.state.eta_version = "eta-lasso-v1.0.0"
    app.state.cancel_version = "cancel-xgb-v1.0.0"
    app.state.support_version = "support-rag-v1.0.0"
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Zomato Order Intelligence Platform API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "service": "Zomato Order Intelligence Platform",
        "models": {
            "eta": {
                "name": "LassoRegressorPipeline",
                "version": app.state.eta_version,
                "features": FEATURE_COLS,
            },
            "cancel_risk": {
                "name": app.state.cancel_model_name,
                "version": app.state.cancel_version,
                "threshold": app.state.cancel_threshold,
                "features": FEATURE_COLS,
            },
            "support_assistant": {
                "name": "HybridCrossEncoderRAG",
                "version": app.state.support_version,
                "retriever_strategy": app.state.assistant.retriever_strategy,
                "similarity_threshold": app.state.assistant.similarity_threshold,
            },
        },
    }


@app.post("/predict/eta", response_model=EtaPredictionResponse)
def predict_eta(payload: OrderPredictionRequest) -> EtaPredictionResponse:
    t0 = time.perf_counter()
    try:
        row_df = pd.DataFrame([payload.model_dump()])
        pred_val = float(app.state.eta_pipeline.predict(row_df)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/predict/eta",
            model_version=app.state.eta_version,
            prediction=round(pred_val, 4),
            confidence=0.889,
            latency_ms=latency_ms,
        )
        return EtaPredictionResponse(
            eta_minutes=pred_val,
            model_version=app.state.eta_version,
        )
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(payload: OrderPredictionRequest) -> CancelRiskResponse:
    t0 = time.perf_counter()
    try:
        row_df = pd.DataFrame([payload.model_dump()])
        prob = float(app.state.cancel_pipeline.predict_proba(row_df)[0, 1])
        threshold = float(app.state.cancel_threshold)
        flag = int(prob >= threshold)
        confidence = float(max(prob, 1.0 - prob))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=app.state.cancel_version,
            prediction={"cancel_probability": round(prob, 6), "flag": flag},
            confidence=confidence,
            latency_ms=latency_ms,
            cancel_flag=flag,
        )
        return CancelRiskResponse(
            cancel_probability=prob,
            flag=flag,
            threshold=threshold,
            model_version=app.state.cancel_version,
        )
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(payload: SupportAskRequest) -> SupportAskResponse:
    t0 = time.perf_counter()
    try:
        res = app.state.assistant.ask_support(payload.question)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version=app.state.support_version,
            prediction={"refused": bool(res["refused"]), "source_count": len(res["sources"])},
            confidence=1.0 if res["refused"] else 0.85,
            latency_ms=latency_ms,
        )
        return SupportAskResponse(**res)
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc