"""HTTP cross-encoder reranker client (`BAAI/bge-reranker-v2-m3` on `:11435`).

Ollama has no `/rerank` API, so cross-encoder reranking is served over Cohere-style
`POST /rerank` by our local `python -m rag.reranker_server` (or vLLM).
Uses a short timeout so offline reranker servers fail fast and retrieval degrades gracefully.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_URL = "http://127.0.0.1:11435"


class Reranker(Protocol):
    model: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class HttpReranker:
    """Cohere-style HTTP `/rerank` client for `BAAI/bge-reranker-v2-m3`."""

    provider = "http"

    def __init__(
        self,
        url: str = DEFAULT_RERANK_URL,
        model: str = DEFAULT_RERANK_MODEL,
        *,
        api_key: str | None = None,
        timeout_s: float = 2.0,
        offline_cooldown_s: float = 30.0,
    ) -> None:
        self.base_url = url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._offline_cooldown_s = offline_cooldown_s
        self._offline_until: float = 0.0

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        if time.monotonic() < self._offline_until:
            raise RuntimeError(f"Reranker temporarily skipped (server offline at {self.base_url})")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps(
            {"model": self.model, "query": query, "documents": documents}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/rerank",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            self._offline_until = time.monotonic() + self._offline_cooldown_s
            raise RuntimeError(f"Reranker HTTP call failed ({self.base_url}/rerank): {exc}") from exc

        scores = [0.0] * len(documents)
        for item in data.get("results", []):
            idx = int(item["index"])
            if 0 <= idx < len(scores):
                scores[idx] = float(item["relevance_score"])
        return scores


def resolve_reranker(
    *,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
) -> HttpReranker:
    """Instantiate the Digital Twin HTTP cross-encoder reranker from `KB_RERANK_*` env vars."""
    return HttpReranker(
        url=(url or os.environ.get("KB_RERANK_URL", DEFAULT_RERANK_URL)).strip(),
        model=(model or os.environ.get("KB_RERANK_MODEL", DEFAULT_RERANK_MODEL)).strip(),
        api_key=(api_key or os.environ.get("KB_RERANK_API_KEY") or "").strip() or None,
        timeout_s=float(os.environ.get("KB_RERANK_TIMEOUT_S", "5.0") or "5.0"),
    )
