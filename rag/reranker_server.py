"""Standalone Cohere-style HTTP Cross-Encoder Reranker Server (`BAAI/bge-reranker-v2-m3`).

Lives self-contained inside `Agentic_Fault_detection` (zero dependency on external folders).
Serves `POST /rerank`, `POST /v1/rerank`, and `GET /health` on port 11435 so the Digital Twin
hybrid retriever can rerank candidates alongside Ollama (`:11434`).

Run (after `uv sync --extra reranker-gpu` or `--extra reranker` for CPU):
    uv run python -m rag.reranker_server
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.llm import load_dotenv

log = logging.getLogger("ocp.reranker_server")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


@dataclass
class RerankerServerSettings:
    model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cuda"  # "cuda" or "cpu"
    host: str = "127.0.0.1"
    port: int = 11435
    api_key: str | None = None
    batch_size: int = 32
    concurrency: int = 2
    max_documents: int = 100
    max_chars: int = 4000
    model_cache_dir: Path = WORKSPACE_ROOT / "var" / "models"

    @classmethod
    def from_env(cls) -> "RerankerServerSettings":
        load_dotenv(WORKSPACE_ROOT / ".env")
        return cls(
            model=os.environ.get("RERANK_MODEL", os.environ.get("KB_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")).strip(),
            device=os.environ.get("RERANK_DEVICE", "cuda").strip().lower(),
            host=os.environ.get("RERANK_HOST", "127.0.0.1").strip(),
            port=int(os.environ.get("RERANK_PORT", "11435")),
            api_key=(os.environ.get("RERANK_API_KEY") or os.environ.get("KB_RERANK_API_KEY") or "").strip() or None,
            batch_size=int(os.environ.get("RERANK_BATCH_SIZE", "32")),
            concurrency=int(os.environ.get("RERANK_CONCURRENCY", "2")),
            max_documents=int(os.environ.get("RERANK_MAX_DOCUMENTS", "100")),
            max_chars=int(os.environ.get("RERANK_MAX_CHARS", "4000")),
            model_cache_dir=Path(os.environ.get("RERANK_CACHE_DIR", str(WORKSPACE_ROOT / "var" / "models"))),
        )


class Scorer(Protocol):
    name: str
    device: str
    providers: list[str]

    def score(self, query: str, documents: list[str]) -> list[float]: ...


def _session_providers(obj: object) -> list[str]:
    for _ in range(4):
        if hasattr(obj, "get_providers"):
            return list(obj.get_providers())  # type: ignore[attr-defined]
        obj = getattr(obj, "model", None)
        if obj is None:
            break
    return []


class CrossEncoderScorer:
    """ONNX Runtime cross-encoder (`BAAI/bge-reranker-v2-m3`) via fastembed."""

    def __init__(self, settings: RerankerServerSettings) -> None:
        cuda = settings.device == "cuda"
        if cuda:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError(
                    "RERANK_DEVICE=cuda but ONNX Runtime has no CUDAExecutionProvider. "
                    "Install GPU extra (`uv sync --extra reranker-gpu`) or set RERANK_DEVICE=cpu."
                )

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        self._model = TextCrossEncoder(
            model_name=settings.model,
            cache_dir=str(settings.model_cache_dir),
            cuda=cuda,
        )
        self.providers = _session_providers(self._model)
        if cuda and "CUDAExecutionProvider" not in self.providers:
            raise RuntimeError(f"Cross-encoder failed to start on CUDA (providers={self.providers}).")
        self.name = settings.model
        self.device = settings.device
        self._batch = settings.batch_size
        # Warm up kernels on startup
        self.score("warm up", ["initialising cross-encoder kernels"])
        log.info("Loaded %s on %s in %.1fs (providers=%s)", self.name, self.device, time.perf_counter() - started, self.providers)

    def score(self, query: str, documents: list[str]) -> list[float]:
        logits = self._model.rerank(query, documents, batch_size=self._batch)
        return [sigmoid(float(v)) for v in logits]


class TextDocument(BaseModel):
    text: str


class RerankRequest(BaseModel):
    model: str | None = None
    query: str
    documents: list[str | TextDocument]
    top_n: int | None = Field(default=None, ge=1)
    return_documents: bool = False


class RerankResultItem(BaseModel):
    index: int
    relevance_score: float
    document: TextDocument | None = None


class RerankResponse(BaseModel):
    id: str
    model: str
    results: list[RerankResultItem]
    usage: dict[str, int]


def create_reranker_app(settings: RerankerServerSettings, scorer: Scorer) -> FastAPI:
    app = FastAPI(title="OCP Cross-Encoder Reranker", version="1.0.0")
    slots = asyncio.Semaphore(max(1, settings.concurrency))

    def authorised(request: Request) -> None:
        if not settings.api_key:
            return
        sent = request.headers.get("authorization", "")
        token = sent[7:] if sent[:7].lower() == "bearer " else ""
        if not hmac.compare_digest(token.encode(), settings.api_key.encode()):
            raise HTTPException(401, "Missing or invalid Bearer token.")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "model": scorer.name, "device": scorer.device, "providers": scorer.providers}

    @app.post("/rerank", response_model=RerankResponse, response_model_exclude_none=True, dependencies=[Depends(authorised)])
    @app.post("/v1/rerank", response_model=RerankResponse, response_model_exclude_none=True, dependencies=[Depends(authorised)])
    async def rerank(req: RerankRequest) -> RerankResponse:
        if req.model and req.model.lower() != scorer.name.lower():
            raise HTTPException(400, f"Server runs {scorer.name}, not {req.model}.")
        if len(req.documents) > settings.max_documents:
            raise HTTPException(413, f"{len(req.documents)} documents exceeds max {settings.max_documents}.")
        texts = [(d if isinstance(d, str) else d.text)[: settings.max_chars] for d in req.documents]
        scores: list[float] = []
        if texts:
            async with slots:
                scores = await asyncio.to_thread(scorer.score, req.query, texts)
        order = sorted(range(len(texts)), key=lambda i: -scores[i])[: req.top_n]
        return RerankResponse(
            id=uuid.uuid4().hex,
            model=scorer.name,
            results=[
                RerankResultItem(
                    index=i,
                    relevance_score=scores[i],
                    document=TextDocument(text=texts[i]) if req.return_documents else None,
                )
                for i in order
            ],
            usage={"documents": len(texts)},
        )

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = RerankerServerSettings.from_env()
    scorer = CrossEncoderScorer(settings)
    app = create_reranker_app(settings, scorer)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
