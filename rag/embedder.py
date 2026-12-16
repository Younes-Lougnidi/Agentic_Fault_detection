"""Ollama dense embedding client (`bge-m3`, 1024 dims) and contextual prefixing.

Follows the PdM-Digital-Twin retrieval architecture:
- Contextual prefix (`embed_context`): prepends equipment ID, document title, and section heading
  so short technical rows/specs retain full asset context in vector space.
- Native Ollama `/api/embed` with `truncate=True`, batching, retries, and L2 row normalization.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

import numpy as np

from rag.models import DocumentChunk

DEFAULT_EMBED_MODEL = "bge-m3"
DEFAULT_EMBED_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_DIM = 1024


def normalize_vectors(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize vectors into float32 unit vectors for exact cosine inner products."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, 1e-9)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-9)
    return (arr / norms).astype(np.float32)


def embed_context(chunk: DocumentChunk) -> str:
    """Contextual prefix: a row or short spec alone does not say which machine or section it belongs to."""
    label = chunk.title or ""
    eq = chunk.equipment_id if chunk.equipment_id and chunk.equipment_id != "general" else ""
    if eq and eq.lower() not in label.lower():
        label = f"{eq} {label}".strip()
    prefix = " > ".join(p for p in (label, chunk.section) if p)
    return f"{prefix}\n{chunk.content}" if prefix else chunk.content


class Embedder(Protocol):
    model: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class OllamaEmbedder:
    """Ollama native `/api/embed` client (default: `bge-m3`, 1024 dims)."""

    provider = "ollama"

    def __init__(
        self,
        url: str = DEFAULT_EMBED_URL,
        model: str = DEFAULT_EMBED_MODEL,
        dim: int = DEFAULT_EMBED_DIM,
        *,
        batch_size: int = 32,
        timeout_s: float = 30.0,
        query_timeout_s: float = 5.0,
        retries: int = 2,
    ) -> None:
        base = url.rstrip("/")
        self.base_url = base[:-3] if base.endswith("/v1") else base
        self.model = model
        self.dim = dim
        self.batch_size = max(1, batch_size)
        self.timeout_s = timeout_s
        self.query_timeout_s = query_timeout_s
        self.retries = max(1, retries)

    def _call_batch(self, texts: list[str], *, timeout_s: float) -> list[list[float]]:
        endpoint = f"{self.base_url}/api/embed"
        payload = json.dumps({"model": self.model, "input": texts, "truncate": True}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        delay = 0.4
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                vectors = data.get("embeddings") or []
                if vectors and self.dim and len(vectors[0]) != self.dim:
                    raise ValueError(
                        f"{self.model} returned {len(vectors[0])} dims, expected KB_EMBED_DIM={self.dim}"
                    )
                return vectors
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.retries - 1:
                    time.sleep(delay)
                    delay *= 2.0
        assert last_err is not None
        raise RuntimeError(f"Ollama embed call failed ({endpoint}, model={self.model}): {last_err}") from last_err

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            all_vecs.extend(self._call_batch(texts[i : i + self.batch_size], timeout_s=self.timeout_s))
        return normalize_vectors(np.array(all_vecs, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vecs = self._call_batch([text], timeout_s=self.query_timeout_s)
        return normalize_vectors(np.array(vecs, dtype=np.float32))[0]

    def is_available(self, timeout_s: float = 2.0) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.status == 200
        except Exception:
            return False


def resolve_embedder(
    *,
    model: str | None = None,
    url: str | None = None,
    dim: int | None = None,
) -> OllamaEmbedder:
    """Instantiate the Digital Twin Ollama embedder from args or `KB_EMBED_*` env vars."""
    return OllamaEmbedder(
        url=(url or os.environ.get("KB_EMBED_URL", DEFAULT_EMBED_URL)).strip(),
        model=(model or os.environ.get("KB_EMBED_MODEL", DEFAULT_EMBED_MODEL)).strip(),
        dim=dim or int(os.environ.get("KB_EMBED_DIM", str(DEFAULT_EMBED_DIM))),
    )
