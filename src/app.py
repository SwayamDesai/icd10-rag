"""
FastAPI application — entry point for the ICD-10 RAG service.

Endpoints:
  POST /predict   — clinical note → ICD-10 code
  GET  /health    — liveness + dependency status
  POST /feedback  — human correction for future retraining

Run with:
  uvicorn src.app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.cache import SemanticCache
from src.inference import VLLMClient
from src.retrieval import Retriever, extract_diagnosis

logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    note: str = Field(..., min_length=10, description="Clinical note in SOAP format")


class CandidateOut(BaseModel):
    code: str
    description: str
    score: float


class PredictResponse(BaseModel):
    icd10_code: str
    description: str
    confidence: float
    cache_hit: bool
    latency_ms: float
    candidates: list[CandidateOut]


class FeedbackRequest(BaseModel):
    note: str = Field(..., description="Original clinical note")
    predicted_code: str = Field(..., description="Code returned by /predict")
    correct_code: str = Field(..., description="Human-verified correct ICD-10 code")
    annotator: Optional[str] = Field(None, description="Annotator ID or email")


class FeedbackResponse(BaseModel):
    accepted: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    redis_available: bool
    vllm_available: bool
    version: str = "1.0.0"


# ── Application state ─────────────────────────────────────────────────────────


class _AppState:
    retriever: Retriever
    llm: VLLMClient
    cache: SemanticCache


_state = _AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading models and connecting to services…")
    _state.cache = SemanticCache()
    _state.retriever = Retriever()
    _state.llm = VLLMClient()
    logger.info("All services ready.")
    yield
    logger.info("Shutting down.")


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ICD-10 RAG Coding API",
    description="Production-grade clinical ICD-10 code prediction using RAG + LLM.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware: request timing ─────────────────────────────────────────────────


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed:.1f}"
    return response


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    """
    Full RAG pipeline:
      1. Embed note with MedCPT
      2. Check Redis semantic cache
      3. On miss: hybrid Milvus search → cross-encoder rerank → vLLM inference
      4. Cache result
      5. Return code + confidence
    """
    t0 = time.perf_counter()
    note = req.note.strip()
    diagnosis_query = extract_diagnosis(note)

    # Step 1 — embed (extracted diagnosis, not full note — sharper retrieval)
    query_embedding = _state.retriever.encode(diagnosis_query)

    # Step 2 — cache check
    cached = _state.cache.get(query_embedding)
    if cached:
        latency_ms = (time.perf_counter() - t0) * 1000
        return PredictResponse(
            icd10_code=cached["icd10_code"],
            description=cached["description"],
            confidence=0.99,
            cache_hit=True,
            latency_ms=round(latency_ms, 1),
            candidates=[],
        )

    # Step 3 — retrieve + rerank (diagnosis query for both BM25 and cross-encoder)
    candidates = _state.retriever.search(diagnosis_query, query_embedding)
    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No candidates returned from vector store. Check Milvus connection.",
        )

    # Step 4 — LLM inference
    try:
        code, confidence = _state.llm.predict(note, candidates)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    # Find description for chosen code
    description = next(
        (c.description for c in candidates if c.code.upper() == code.upper()),
        candidates[0].description,
    )

    # Step 5 — cache result
    _state.cache.set(query_embedding, code, description)

    latency_ms = (time.perf_counter() - t0) * 1000
    return PredictResponse(
        icd10_code=code,
        description=description,
        confidence=round(confidence, 4),
        cache_hit=False,
        latency_ms=round(latency_ms, 1),
        candidates=[
            CandidateOut(code=c.code, description=c.description, score=round(c.score, 4))
            for c in candidates
        ],
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + dependency health check."""
    return HealthResponse(
        status="ok",
        redis_available=_state.cache.available,
        vllm_available=_state.llm.health_check(),
    )


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(req: FeedbackRequest) -> FeedbackResponse:
    """
    Accept human-verified corrections.
    Currently writes to a JSONL file for offline retraining;
    a future version will trigger online RL fine-tuning.
    """
    import json
    import os
    from datetime import datetime, timezone

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "note": req.note,
        "predicted_code": req.predicted_code,
        "correct_code": req.correct_code,
        "annotator": req.annotator,
    }

    feedback_path = os.path.join("dataset", "feedback.jsonl")
    os.makedirs("dataset", exist_ok=True)
    with open(feedback_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    logger.info(
        "Feedback received: predicted=%s correct=%s",
        req.predicted_code,
        req.correct_code,
    )
    return FeedbackResponse(
        accepted=True,
        message=f"Feedback stored. Correction: {req.predicted_code} → {req.correct_code}",
    )


# ── Exception handlers ────────────────────────────────────────────────────────


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s", request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs."},
    )
