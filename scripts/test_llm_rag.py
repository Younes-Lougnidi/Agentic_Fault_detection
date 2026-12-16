"""End-to-end RAG + AI Model test script.

Prints in order:
  1. RETRIEVED CHUNKS (with BM25 scores, sources, pages, matched terms, and content)
  2. PROMPT SENT TO THE AI MODEL
  3. AI MODEL RESPONSE (using the API key configured in `.env`)

Examples:
    # Test an ML fault prediction scenario
    uv run python scripts/test_llm_rag.py -s misalignment
    uv run python scripts/test_llm_rag.py -s bearing_severe

    # Test a free-text engineering question
    uv run python scripts/test_llm_rag.py -q "What bearing and lubricant does MG160MA use?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.embedder import resolve_embedder
from rag.llm import generate_response, load_dotenv, resolve_llm_config
from rag.models import SearchResult
from rag.pipeline import DiagnosticRAGPipeline
from rag.reranker import resolve_reranker
from scripts.query_demo import DEMO_SCENARIOS


def _print_banner(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def _print_chunks(chunks_by_group: dict[str, list[SearchResult]], *, full_text: bool = True) -> None:
    _print_banner("1. RETRIEVED CHUNKS (BM25F)")
    total = 0
    for group_name, hits in chunks_by_group.items():
        print(f"\n--- Aspect / Group: {group_name} ({len(hits)} chunks) ---")
        for rank, res in enumerate(hits, start=1):
            total += 1
            c = res.chunk
            pages = f" p.{','.join(str(p) for p in c.page_numbers)}" if c.page_numbers else ""
            print(
                f"\n[{rank}] {c.chunk_id} | {c.source_file}{pages} | {c.section}\n"
                f"    Equipment: {c.equipment_id} | DocType: {c.doc_type} | BM25 Score: {res.score}\n"
                f"    Matched terms: {', '.join(res.matched_terms)}"
            )
            content = c.content if full_text else (c.content[:400] + ("..." if len(c.content) > 400 else ""))
            for line in content.splitlines():
                print(f"    | {line}")
    print(f"\nTotal retrieved chunks shown: {total}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the AI model response on top of the OCP BM25F RAG system"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--scenario",
        "-s",
        choices=list(DEMO_SCENARIOS.keys()),
        help="Run one of the built-in ML prediction diagnostic scenarios",
    )
    group.add_argument(
        "--query",
        "-q",
        type=str,
        help="Run a free-text engineering question against the BM25 RAG",
    )
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Top-k chunks for --query mode (default: 5)")
    parser.add_argument(
        "--top-k-per-aspect",
        type=int,
        default=3,
        help="Top-k chunks per aspect for --scenario mode (default: 3)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=ROOT / ".env",
        help="Path to .env file containing your API key (default: .env)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print retrieved chunks and prompt without calling the external AI API",
    )
    args = parser.parse_args()
    load_dotenv(args.env_file)

    index_path = ROOT / "data" / "bm25_index.json"
    embedder = resolve_embedder()
    reranker = resolve_reranker()
    if index_path.exists():
        pipeline = DiagnosticRAGPipeline.from_index_file(
            index_path,
            embedder=embedder,
            reranker=reranker,
        )
    else:
        pipeline = DiagnosticRAGPipeline.from_directories(
            ROOT / "Datasheets",
            ROOT / "knowledge_base",
            save_index_to=index_path,
            reranker=reranker,
        )

    # Build retrieved chunks + prompt
    if args.query:
        hits = pipeline.search(args.query, top_k=args.top_k)
        chunks_by_group = {"free_text_search": hits}
        prompt = pipeline.build_qa_prompt(args.query, hits)
    else:
        scenario_name = args.scenario or "misalignment"
        prediction = DEMO_SCENARIOS[scenario_name]
        report = pipeline.explain_ml_prediction(prediction, top_k_per_aspect=args.top_k_per_aspect)
        chunks_by_group = report.retrieved_by_aspect
        prompt = report.llm_prompt

    # 1. Print Retrieved Chunks
    _print_chunks(chunks_by_group, full_text=True)

    # 2. Print Prompt
    _print_banner("2. PROMPT SENT TO AI MODEL")
    print(prompt)

    # 3. Call AI Model & Print Response
    _print_banner("3. AI MODEL RESPONSE")
    if args.dry_run:
        print("[Dry run enabled — skipping API call.]")
        return

    config = resolve_llm_config(args.env_file)
    if config is None:
        print(
            f"No LLM configured in {args.env_file}.\n"
            f"Set GEMINI_API_KEY=... (for Gemini) or LLM_PROVIDER=ollama & OLLAMA_LLM_MODEL=gemma4:26b (for Ollama)."
        )
        return

    print(
        f"Calling provider={config.provider} model={config.model} "
        f"(retrieval_mode={pipeline.retrieval_mode}) ..."
    )
    response = generate_response(prompt, config)
    print(f"Completed with {response.provider}:{response.model} in {response.latency_s:.2f}s | usage={response.usage}\n")
    print(response.text)
    print("=" * 90)


if __name__ == "__main__":
    main()
