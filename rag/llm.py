"""Lightweight .env loader and resilient multi-provider LLM client (Google Gemini + local Ollama).

- Gemini: automatic retry & fallback across Flash-Lite models on transient HTTP 503/429 spikes.
- Ollama: native `/api/chat` (not OpenAI-compatible) so `num_ctx` and `keep_alive` are honored
  explicitly (matching PdM-Digital-Twin's `docs/ollama.md` for `gemma4:26b` on 24 GB VRAM).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
)
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:26b"
DEFAULT_OLLAMA_NUM_CTX = 32_768
DEFAULT_OLLAMA_KEEP_ALIVE = "30m"

TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class GeminiAPIError(RuntimeError):
    """Raised when the upstream LLM API returns an error response."""

    def __init__(self, message: str, *, status_code: int | None = None, transient: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.transient = transient


LLMAPIError = GeminiAPIError


@dataclass
class GeminiConfig:
    api_key: str
    model: str = DEFAULT_GEMINI_MODEL
    fallback_models: tuple[str, ...] = field(default_factory=lambda: DEFAULT_FALLBACK_MODELS)
    temperature: float = 0.2
    max_tokens: int = 2048
    max_retries_per_model: int = 2
    provider: str = "gemini"


@dataclass
class OllamaConfig:
    url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_OLLAMA_MODEL
    temperature: float = 0.2
    max_tokens: int = 2048
    num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    keep_alive: str = DEFAULT_OLLAMA_KEEP_ALIVE
    provider: str = "ollama"


LLMConfig = GeminiConfig | OllamaConfig


@dataclass
class GeminiResponse:
    model: str
    text: str
    latency_s: float
    usage: dict[str, Any]
    provider: str = "gemini"


LLMResponse = GeminiResponse


def load_dotenv(env_path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE `.env` file and populate missing environment variables."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        loaded[key] = value
        if key not in os.environ or not os.environ[key].strip():
            os.environ[key] = value
    return loaded


def resolve_gemini_config(env_path: Path | None = None) -> GeminiConfig | None:
    """Resolve Gemini API key and model settings from `.env` + environment variables."""
    if env_path is not None:
        load_dotenv(env_path)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.2") or "0.2")
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2048") or "2048")
    raw_fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS", "").strip()
    fallbacks = (
        tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
        if raw_fallbacks
        else DEFAULT_FALLBACK_MODELS
    )

    return GeminiConfig(
        api_key=api_key,
        model=model,
        fallback_models=fallbacks,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def resolve_ollama_config(env_path: Path | None = None) -> OllamaConfig:
    """Resolve local Ollama LLM settings from `.env` + environment variables."""
    if env_path is not None:
        load_dotenv(env_path)

    base = (
        os.environ.get("OLLAMA_URL")
        or os.environ.get("KB_LLM_URL")
        or DEFAULT_OLLAMA_URL
    ).strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    model = (
        os.environ.get("OLLAMA_LLM_MODEL")
        or os.environ.get("KB_LLM_MODEL")
        or DEFAULT_OLLAMA_MODEL
    ).strip()
    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.2") or "0.2")
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2048") or "2048")
    num_ctx = int(
        os.environ.get("OLLAMA_NUM_CTX")
        or os.environ.get("KB_LLM_CONTEXT_WINDOW")
        or str(DEFAULT_OLLAMA_NUM_CTX)
    )
    keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE).strip() or DEFAULT_OLLAMA_KEEP_ALIVE
    return OllamaConfig(
        url=base,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        keep_alive=keep_alive,
    )


def resolve_llm_config(env_path: Path | None = None) -> LLMConfig | None:
    """Resolve active LLM provider (`LLM_PROVIDER=auto|gemini|ollama`)."""
    if env_path is not None:
        load_dotenv(env_path)

    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    if provider == "ollama":
        return resolve_ollama_config(None)
    if provider == "gemini":
        return resolve_gemini_config(None)
    # Auto mode: use Gemini when GEMINI_API_KEY is present, otherwise Ollama if OLLAMA_LLM_MODEL is set
    gemini_cfg = resolve_gemini_config(None)
    if gemini_cfg is not None:
        return gemini_cfg
    if os.environ.get("OLLAMA_LLM_MODEL") or os.environ.get("KB_LLM_MODEL"):
        return resolve_ollama_config(None)
    return None


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: int = 45,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise GeminiAPIError(
            f"HTTP {exc.code} from {url}: {body}",
            status_code=exc.code,
            transient=exc.code in TRANSIENT_HTTP_CODES,
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GeminiAPIError(
            f"Network/timeout error calling {url}: {exc}",
            status_code=None,
            transient=True,
        ) from exc


def _generate_ollama(prompt: str, config: OllamaConfig, *, timeout_s: int = 120) -> GeminiResponse:
    """Call Ollama native `/api/chat` with `num_ctx`, `keep_alive`, and `think=False` (PdM-Digital-Twin pattern)."""
    t0 = time.perf_counter()
    url = f"{config.url}/api/chat"
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": config.model,
        "stream": False,
        "keep_alive": config.keep_alive,
        "think": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {
            "num_ctx": config.num_ctx,
            "temperature": config.temperature,
            "num_predict": config.max_tokens,
        },
    }
    try:
        raw = _http_post_json(url, payload, headers, timeout_s=timeout_s)
    except GeminiAPIError as exc:
        if exc.status_code == 400 and "does not support thinking" in str(exc).lower():
            payload.pop("think", None)
            raw = _http_post_json(url, payload, headers, timeout_s=timeout_s)
        else:
            raise
    msg = raw.get("message") or {}
    text = str(msg.get("content", "")).strip()
    if not text:
        raise GeminiAPIError(f"Ollama ({config.model}) returned empty content: {raw}", transient=False)
    usage = {
        "promptTokenCount": raw.get("prompt_eval_count", 0),
        "candidatesTokenCount": raw.get("eval_count", 0),
        "totalTokenCount": (raw.get("prompt_eval_count", 0) or 0) + (raw.get("eval_count", 0) or 0),
    }
    return GeminiResponse(
        model=config.model,
        text=text,
        latency_s=round(time.perf_counter() - t0, 2),
        usage=usage,
        provider="ollama",
    )


def generate_response(prompt: str, config: LLMConfig, *, timeout_s: int = 45) -> GeminiResponse:
    """Send a grounded RAG prompt to Ollama or Gemini (with automatic 503 retry/fallback on Gemini)."""
    if isinstance(config, OllamaConfig):
        return _generate_ollama(prompt, config, timeout_s=max(timeout_s, 120))

    t0 = time.perf_counter()
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": config.api_key,
    }
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": config.temperature,
            "maxOutputTokens": config.max_tokens,
        },
    }

    models_to_try: list[str] = []
    for m in (config.model, *config.fallback_models):
        if m and m not in models_to_try:
            models_to_try.append(m)

    last_error: Exception | None = None
    attempts = max(1, config.max_retries_per_model)

    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        for attempt in range(1, attempts + 1):
            try:
                raw = _http_post_json(url, payload, headers, timeout_s=timeout_s)
                candidates = raw.get("candidates") or []
                if not candidates:
                    raise GeminiAPIError(f"Gemini ({model_name}) returned no candidates: {raw}", transient=False)
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                usage = raw.get("usageMetadata", {})
                return GeminiResponse(
                    model=model_name,
                    text=text,
                    latency_s=round(time.perf_counter() - t0, 2),
                    usage=usage,
                    provider="gemini",
                )
            except GeminiAPIError as exc:
                last_error = exc
                if not exc.transient:
                    if exc.status_code == 404:
                        break
                    raise
                if attempt < attempts:
                    time.sleep(1.5 * attempt)

    assert last_error is not None
    raise last_error
