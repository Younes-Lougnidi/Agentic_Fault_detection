"""FastAPI service exposing the OCP BM25 RAG system for agent & dashboard integration.

Run with:
    uv run uvicorn rag.api:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.models import DiagnosticReport, MLPrediction, SearchFilter, SearchResult
from rag.pipeline import DiagnosticRAGPipeline

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATASHEETS_DIR = WORKSPACE_ROOT / "Datasheets"
KNOWLEDGE_BASE_DIR = WORKSPACE_ROOT / "knowledge_base"
INDEX_PATH = WORKSPACE_ROOT / "data" / "bm25_index.json"

app = FastAPI(
    title="OCP Predictive Maintenance BM25 RAG API",
    version="1.0.0",
    description="BM25F retrieval and ML-prediction grounding service for motors, pumps, and gearboxes.",
)

_pipeline: DiagnosticRAGPipeline | None = None


def get_pipeline() -> DiagnosticRAGPipeline:
    global _pipeline
    if _pipeline is None:
        if INDEX_PATH.exists():
            _pipeline = DiagnosticRAGPipeline.from_index_file(INDEX_PATH)
        else:
            _pipeline = DiagnosticRAGPipeline.from_directories(
                DATASHEETS_DIR, KNOWLEDGE_BASE_DIR, save_index_to=INDEX_PATH
            )
    return _pipeline


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    search_filter: SearchFilter | None = None
    equipment_boost: list[str] | None = None


class DiagnoseRequest(BaseModel):
    prediction: MLPrediction
    top_k_per_aspect: int = Field(3, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, object]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "engine": "BM25F (Okapi BM25+ multi-field)",
        "indexed_chunks": pipeline.index.num_docs,
        "index_path": str(INDEX_PATH),
    }


@app.post("/rebuild-index")
def rebuild_index() -> dict[str, object]:
    global _pipeline
    _pipeline = DiagnosticRAGPipeline.from_directories(
        DATASHEETS_DIR, KNOWLEDGE_BASE_DIR, save_index_to=INDEX_PATH
    )
    return {
        "status": "rebuilt",
        "indexed_chunks": _pipeline.index.num_docs,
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
    )


@app.post("/diagnose", response_model=DiagnosticReport)
def diagnose(req: DiagnoseRequest) -> DiagnosticReport:
    pipeline = get_pipeline()
    try:
        return pipeline.explain_ml_prediction(
            req.prediction,
            top_k_per_aspect=req.top_k_per_aspect,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
