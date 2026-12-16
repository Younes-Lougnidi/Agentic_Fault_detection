# OCP Predictive Vibration Monitoring — BM25 RAG System

A domain-tuned **Multi-Field Okapi BM25+ (BM25F)** Retrieval-Augmented Generation (RAG) engine built for the OCP Predictive Maintenance Initiative. It grounds specialist ML fault predictions (fault detected/healthy, fault type, and severity level) in OEM Grundfos datasheets, ISO 20816-3 / IEC 60034-14 vibration severity standards, OCP system architecture specs, and spare parts catalogues.

## Architecture

Following the OCP Predictive Vibration Monitoring architecture:
- **ML Models + Behaviour Analytics** diagnose (*fault detected?*, *fault type*, *confidence*, *severity 0–6*, *Health Index*).
- **BM25F RAG Engine** retrieves authoritative context across 3 diagnostic aspects:
  1. **Equipment OEM Baseline**: bearings, lubrication (`UNIREX N3`), rated speed/current, IEC 60034-14 vibration test reports.
  2. **Fault & Severity Rules**: ISO 20816-3 vibration zones (A–D), severity tiers (0–6), physical signature checks (1X/2X, BPFO/BPFI, VPF, MCSA).
  3. **Maintenance & Spare Parts**: exact Grundfos spare part kit numbers (`Kit, Coupling`, `Kit, Bearing`, `Impeller`, etc.) and back pull-out service procedures.
- **Grounded Output**: emits both a structured `DiagnosticReport` (deterministic, works offline) and a strictly governed `llm_prompt` ready for any LLM agent.

## Project Structure

- `Datasheets/Datasheets/` — OEM Grundfos PDFs (`Motor_MG160MA`, `Motor_MG180MB`, `Pump_NK80-160`, `Pump_NK80-250`)
- `knowledge_base/` — Curated Markdown knowledge (`ocp_system_architecture.md`, `vibration_datasets_catalog.md`, `iso_20816_fault_diagnostics.md`)
- `rag/` — Core package (`models.py`, `tokenizer.py`, `ingestion.py`, `bm25.py`, `pipeline.py`, `api.py`)
- `scripts/build_index.py` — Ingests all PDFs + Markdown files into `data/bm25_index.json`
- `scripts/query_demo.py` — Free-text BM25 search & simulated ML prediction scenarios
- `tests/test_bm25_rag.py` — Automated retrieval & diagnostic verification tests

## Quick Start (with `uv`)

```powershell
# 1. Install dependencies & create .venv
uv sync

# 2. Build the BM25F index
uv run python scripts/build_index.py

# 3. Run a free-text BM25 query
uv run python scripts/query_demo.py -q "MG160MA bearing code and lubricant"

# 4. Run simulated ML fault diagnostic scenarios
uv run python scripts/query_demo.py -s misalignment
uv run python scripts/query_demo.py -s all

# 5. Run tests
uv run python tests/test_bm25_rag.py

# 6. Evaluate Recall@3, Recall@5, Recall@10 against ground truth
uv run python scripts/evaluate_rag.py

# 7. Test live AI model response (put your API key in .env first)
uv run python scripts/test_llm_rag.py -s misalignment
uv run python scripts/test_llm_rag.py -q "What bearing and grease does MG160MA use?"

# 8. Start FastAPI backend for agent / frontend dashboard integration (Swagger UI at /docs)
uv run uvicorn rag.api:app --reload --port 8000
```

## FastAPI Endpoints (`rag/api.py`)

CORS is enabled by default (`CORS_ALLOW_ORIGINS=*`, configurable in `.env`).

| Method & Path | Purpose |
|---|---|
| `GET /health` | Index chunk count, Gemini config status, active chat sessions, and feedback count |
| `POST /search` | Direct BM25F search over OEM datasheets, ISO rules, and playbooks |
| `POST /diagnose` | Ground an `MLPrediction` deterministically (set `"include_llm": true` to also generate `ai_explanation` via Gemini) |
| `POST /chat` | Multi-turn asset-aware Gemini copilot with `session_id`, `active_prediction`, conversation `history`, and inline citations |
| `GET /chat/{session_id}` | Inspect stored conversation history and active asset context |
| `DELETE /chat/{session_id}` | Reset / clear a chat session |
| `POST /feedback` | Record OCP expert `confirmed` / `rejected` / `modified` verdicts and work-order notes (`data/feedback_log.jsonl`) |
| `GET /feedback` | List recorded expert feedback (supports `?asset_id=P-102&limit=50`) |
| `POST /rebuild-index` | Rebuild `data/bm25_index.json` from `Datasheets/` and `knowledge_base/` |
