"""FastAPI service exposing the OCP BM25F RAG system for agent & dashboard integration.

Endpoints:
    GET  /health            Service, index, LLM, session & feedback status
    POST /search            Direct BM25F search over OEM datasheets & ISO/OCP KB
    POST /diagnose          ML-prediction grounding (+ optional live Gemini brief via include_llm)
    POST /chat              Multi-turn asset-aware Gemini chatbot with session memory & citations
    GET  /chat/{session_id} Inspect stored conversation history & active asset context
    DELETE /chat/{session_id} Clear a chat session ("New Chat")
    POST /feedback          Record OCP expert Confirm / Reject / Modify verdicts & work-order notes
    GET  /feedback          Retrieve recorded expert feedback entries
    POST /rebuild-index     Rebuild data/bm25_index.json from Datasheets & knowledge_base

Run with:
    uv run uvicorn rag.api:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.embedder import resolve_embedder
from rag.hybrid import SearchProfile
from rag.llm import (
    GeminiAPIError,
    GeminiConfig,
    LLMConfig,
    generate_response,
    load_dotenv,
    resolve_gemini_config,
    resolve_llm_config,
)
from rag.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Citation,
    DiagnosticReport,
    FeedbackRecord,
    FeedbackRequest,
    MLPrediction,
    SearchFilter,
    SearchResult,
)
from rag.pipeline import DiagnosticRAGPipeline
from rag.reranker import resolve_reranker

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATASHEETS_DIR = WORKSPACE_ROOT / "Datasheets"
KNOWLEDGE_BASE_DIR = WORKSPACE_ROOT / "knowledge_base"
INDEX_PATH = WORKSPACE_ROOT / "data" / "bm25_index.json"
VECTOR_INDEX_PATH = WORKSPACE_ROOT / "data" / "vector_index.npz"
ENV_PATH = WORKSPACE_ROOT / ".env"
FEEDBACK_LOG_PATH = WORKSPACE_ROOT / "data" / "feedback_log.jsonl"

MAX_CHAT_SESSIONS = 200
MAX_SESSION_MESSAGES = 40

# Load .env early so CORS_ALLOW_ORIGINS / GEMINI_* are available at import time
load_dotenv(ENV_PATH)


def _parse_cors_origins() -> tuple[list[str], bool]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"], False
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return (origins or ["*"]), bool(origins)


app = FastAPI(
    title="OCP Predictive Maintenance BM25 RAG API",
    version="1.1.0",
    description=(
        "BM25F retrieval, ML-prediction grounding, multi-turn Gemini copilot chat, "
        "and expert feedback API for OCP Predictive Vibration Monitoring."
    ),
)

_cors_origins, _cors_credentials = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class _ChatSessionState:
    session_id: str
    active_prediction: MLPrediction | None = None
    history: list[ChatMessage] = field(default_factory=list)
    updated_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


_pipeline: DiagnosticRAGPipeline | None = None
_sessions_lock = threading.Lock()
_chat_sessions: dict[str, _ChatSessionState] = {}
_feedback_lock = threading.Lock()


def get_pipeline() -> DiagnosticRAGPipeline:
    global _pipeline
    if _pipeline is None:
        embedder = resolve_embedder()
        reranker = resolve_reranker()
        if INDEX_PATH.exists():
            _pipeline = DiagnosticRAGPipeline.from_index_file(
                INDEX_PATH,
                vector_index_path=VECTOR_INDEX_PATH,
                embedder=embedder,
                reranker=reranker,
            )
        else:
            _pipeline = DiagnosticRAGPipeline.from_directories(
                DATASHEETS_DIR,
                KNOWLEDGE_BASE_DIR,
                save_index_to=INDEX_PATH,
                reranker=reranker,
            )
    return _pipeline


def get_gemini_config() -> LLMConfig | None:
    """Resolve active LLM config (Gemini or local Ollama via `LLM_PROVIDER`)."""
    return resolve_llm_config(ENV_PATH)


def _require_gemini_config() -> LLMConfig:
    cfg = get_gemini_config()
    if cfg is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM provider configured. Set GEMINI_API_KEY=... (for Gemini) or "
                "LLM_PROVIDER=ollama & OLLAMA_LLM_MODEL=gemma4:26b (for local Ollama) in .env, "
                "or pass include_llm=false for offline retrieval."
            ),
        )
    return cfg


def _read_feedback_records() -> list[FeedbackRecord]:
    if not FEEDBACK_LOG_PATH.exists():
        return []
    records: list[FeedbackRecord] = []
    with _feedback_lock:
        for raw_line in FEEDBACK_LOG_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(FeedbackRecord.model_validate_json(line))
            except Exception:
                continue
    return records


def _evict_oldest_session_if_needed() -> None:
    while len(_chat_sessions) >= MAX_CHAT_SESSIONS:
        oldest_key = min(_chat_sessions, key=lambda k: _chat_sessions[k].updated_at_utc)
        _chat_sessions.pop(oldest_key, None)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    search_filter: SearchFilter | None = None
    equipment_boost: list[str] | None = None
    profile: SearchProfile = Field("balanced", description="Digital Twin profile: fast | balanced | accurate")


class DiagnoseRequest(BaseModel):
    prediction: MLPrediction
    top_k_per_aspect: int = Field(3, ge=1, le=10)
    profile: SearchProfile = Field("balanced", description="Digital Twin profile: fast | balanced | accurate")
    include_llm: bool = Field(
        False,
        description="Set true to also call the configured LLM (Gemini or Ollama) to populate `ai_explanation`.",
    )


@app.get("/health")
def health() -> dict[str, object]:
    pipeline = get_pipeline()
    llm_cfg = get_gemini_config()
    with _sessions_lock:
        session_count = len(_chat_sessions)
    feedback_count = len(_read_feedback_records())
    return {
        "status": "ok",
        "engine": "Hybrid RAG (BM25F + Dense RRF + SimHash Dedup + Cross-Encoder Rerank)",
        "retrieval_mode": pipeline.retrieval_mode,
        "indexed_chunks": pipeline.index.num_docs,
        "dense_vectors": len(pipeline.vector_index.chunk_ids) if pipeline.vector_index else 0,
        "embed_model": pipeline.embedder.model if pipeline.embedder else None,
        "rerank_model": pipeline.reranker.model if pipeline.reranker else None,
        "index_path": str(INDEX_PATH),
        "vector_index_path": str(VECTOR_INDEX_PATH),
        "llm_configured": llm_cfg is not None,
        "llm_provider": llm_cfg.provider if llm_cfg is not None else None,
        "gemini_model": llm_cfg.model if llm_cfg is not None else None,
        "llm_model": llm_cfg.model if llm_cfg is not None else None,
        "active_chat_sessions": session_count,
        "feedback_count": feedback_count,
    }


@app.post("/rebuild-index")
def rebuild_index() -> dict[str, object]:
    global _pipeline
    embedder = resolve_embedder()
    reranker = resolve_reranker()
    use_embed = embedder if embedder.is_available() else None
    _pipeline = DiagnosticRAGPipeline.from_directories(
        DATASHEETS_DIR,
        KNOWLEDGE_BASE_DIR,
        save_index_to=INDEX_PATH,
        embedder=use_embed,
        save_vector_index_to=VECTOR_INDEX_PATH if use_embed is not None else None,
        reranker=reranker,
    )
    return {
        "status": "rebuilt",
        "retrieval_mode": _pipeline.retrieval_mode,
        "indexed_chunks": _pipeline.index.num_docs,
        "dense_vectors": len(_pipeline.vector_index.chunk_ids) if _pipeline.vector_index else 0,
        "index_path": str(INDEX_PATH),
    }


@app.post("/search", response_model=list[SearchResult])
def search(req: SearchRequest) -> list[SearchResult]:
    pipeline = get_pipeline()
    return pipeline.search(
        req.query,
        top_k=req.top_k,
        search_filter=req.search_filter,
        equipment_boost=req.equipment_boost,
        profile=req.profile,
    )


@app.post("/diagnose", response_model=DiagnosticReport)
def diagnose(req: DiagnoseRequest) -> DiagnosticReport:
    pipeline = get_pipeline()
    try:
        report = pipeline.explain_ml_prediction(
            req.prediction,
            top_k_per_aspect=req.top_k_per_aspect,
            profile=req.profile,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if req.include_llm:
        config = _require_gemini_config()
        try:
            llm_resp = generate_response(report.llm_prompt, config)
        except GeminiAPIError as exc:
            status = 502 if exc.transient else 500
            raise HTTPException(status_code=status, detail=f"Gemini API error: {exc}") from exc
        report.ai_explanation = llm_resp.text
        report.llm_model = llm_resp.model
        report.llm_latency_s = llm_resp.latency_s
        report.llm_usage = llm_resp.usage

    return report


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    pipeline = get_pipeline()
    session_id = (req.session_id or "").strip() or str(uuid.uuid4())

    with _sessions_lock:
        existing = _chat_sessions.get(session_id)
        if existing is not None:
            effective_prediction = (
                req.active_prediction if req.active_prediction is not None else existing.active_prediction
            )
            prior_history = list(req.history) if req.history is not None else list(existing.history)
        else:
            effective_prediction = req.active_prediction
            prior_history = list(req.history) if req.history is not None else []

    hits = pipeline.chat_retrieve(
        req.message,
        active_prediction=effective_prediction,
        history=prior_history,
        top_k=req.top_k,
        search_filter=req.search_filter,
        profile=req.profile,
    )
    prompt = pipeline.build_chat_prompt(
        req.message,
        hits,
        active_prediction=effective_prediction,
        history=prior_history,
    )

    citations = [
        Citation(
            chunk_id=h.chunk.chunk_id,
            source_file=h.chunk.source_file,
            section=h.chunk.section,
            equipment_id=h.chunk.equipment_id,
            page_numbers=h.chunk.page_numbers,
            score=h.score,
            aspect="chat_retrieval",
        )
        for h in hits
    ]

    active_equipment = (
        [
            eq
            for eq in (
                effective_prediction.motor_model,
                effective_prediction.pump_model,
                effective_prediction.gearbox_model,
            )
            if eq
        ]
        if effective_prediction is not None
        else []
    )

    model_used: str | None = None
    latency_s: float | None = None
    usage: dict[str, Any] | None = None

    if req.include_llm:
        config = _require_gemini_config()
        try:
            llm_resp = generate_response(prompt, config)
        except GeminiAPIError as exc:
            status = 502 if exc.transient else 500
            raise HTTPException(status_code=status, detail=f"Gemini API error: {exc}") from exc
        answer_text = llm_resp.text
        model_used = llm_resp.model
        latency_s = llm_resp.latency_s
        usage = llm_resp.usage
    else:
        top_refs = ", ".join(f"[{c.chunk_id} | {c.source_file}]" for c in citations[:3]) or "no matching chunks"
        answer_text = f"(LLM skipped: include_llm=false) Retrieved {len(citations)} grounded chunks: {top_refs}."

    updated_history = [
        *prior_history,
        ChatMessage(role="user", content=req.message),
        ChatMessage(role="assistant", content=answer_text),
    ][-MAX_SESSION_MESSAGES:]

    with _sessions_lock:
        if session_id not in _chat_sessions:
            _evict_oldest_session_if_needed()
        _chat_sessions[session_id] = _ChatSessionState(
            session_id=session_id,
            active_prediction=effective_prediction,
            history=updated_history,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    return ChatResponse(
        session_id=session_id,
        answer=answer_text,
        citations=citations,
        retrieved_chunks=hits,
        active_asset_id=effective_prediction.asset_id if effective_prediction is not None else None,
        active_equipment=active_equipment,
        history_length=len(updated_history),
        model=model_used,
        latency_s=latency_s,
        usage=usage,
        llm_prompt=prompt,
    )


@app.get("/chat/{session_id}")
def get_chat_session(session_id: str) -> dict[str, Any]:
    with _sessions_lock:
        state = _chat_sessions.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Chat session '{session_id}' not found.")
        return {
            "session_id": state.session_id,
            "active_asset_id": state.active_prediction.asset_id if state.active_prediction else None,
            "active_prediction": state.active_prediction.model_dump() if state.active_prediction else None,
            "history": [m.model_dump() for m in state.history],
            "updated_at_utc": state.updated_at_utc,
        }


@app.delete("/chat/{session_id}")
def delete_chat_session(session_id: str) -> dict[str, Any]:
    with _sessions_lock:
        removed = _chat_sessions.pop(session_id, None)
    if removed is None:
        raise HTTPException(status_code=404, detail=f"Chat session '{session_id}' not found.")
    return {"status": "deleted", "session_id": session_id}


@app.post("/feedback", response_model=FeedbackRecord, status_code=201)
def submit_feedback(req: FeedbackRequest) -> FeedbackRecord:
    record = FeedbackRecord(
        **req.model_dump(),
        feedback_id=str(uuid.uuid4()),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
    with _feedback_lock:
        FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
    return record


@app.get("/feedback", response_model=list[FeedbackRecord])
def list_feedback(
    asset_id: str | None = Query(None, description="Optional plant asset filter, e.g. P-102"),
    limit: int = Query(50, ge=1, le=500),
) -> list[FeedbackRecord]:
    records = _read_feedback_records()
    if asset_id:
        wanted = asset_id.strip().lower()
        records = [r for r in records if r.asset_id.lower() == wanted]
    # Return newest first
    return list(reversed(records))[:limit]
