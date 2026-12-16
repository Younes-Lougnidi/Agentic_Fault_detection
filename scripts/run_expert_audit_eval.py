"""Run the 24 expert audit evaluation cases (`eval/expert-evaluation-cases.json`) against BM25F + Gemini.

Usage:
    # Run specific cases live with Gemini
    uv run python scripts/run_expert_audit_eval.py --ids E04 E05 E06 E19

    # Dry-run retrieval + prompts across all 24 cases (no API calls)
    uv run python scripts/run_expert_audit_eval.py --dry-run

    # Run all 24 cases live and save results for expert review
    uv run python scripts/run_expert_audit_eval.py --save-report eval/expert_eval_run.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.llm import generate_response, resolve_gemini_config
from rag.pipeline import DiagnosticRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expert-evaluation-cases.json against BM25F + Gemini")
    parser.add_argument(
        "--cases-file",
        type=Path,
        default=ROOT / "eval" / "expert-evaluation-cases.json",
        help="Path to expert evaluation cases JSON",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Optional subset of case IDs to run (e.g., E04 E05 E06 E19)",
    )
    parser.add_argument("--top-k", "-k", type=int, default=4, help="Chunks to retrieve per case (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Skip Gemini API calls and inspect retrieval only")
    parser.add_argument("--show-prompt", action="store_true", help="Also print full prompt sent to Gemini")
    parser.add_argument("--save-report", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    index_path = ROOT / "data" / "bm25_index.json"
    if index_path.exists():
        pipeline = DiagnosticRAGPipeline.from_index_file(index_path)
    else:
        pipeline = DiagnosticRAGPipeline.from_directories(
            ROOT / "Datasheets", ROOT / "knowledge_base", save_index_to=index_path
        )

    payload = json.loads(args.cases_file.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if args.ids:
        wanted = {i.upper() for i in args.ids}
        cases = [c for c in cases if c["id"].upper() in wanted]

    config = None if args.dry_run else resolve_gemini_config(ROOT / ".env")
    if not args.dry_run and config is None:
        print("No GEMINI_API_KEY in .env; switching to --dry-run mode.")
        args.dry_run = True

    outputs = []
    for case in cases:
        hits = pipeline.search(case["question"], top_k=args.top_k)
        prompt = pipeline.build_qa_prompt(case["question"], hits)

        print("=" * 88)
        print(f"{case['id']} [{case['kind']}] critical={case.get('critical', False)}")
        print(f"Question : {case['question']}")
        print(f"Expected : {case['expected_behavior']}")
        print("Retrieved:")
        for rank, h in enumerate(hits, start=1):
            print(f"  {rank}. [{h.score:.2f}] {h.chunk.chunk_id} ({h.chunk.doc_type}) — {h.chunk.section}")

        if args.show_prompt:
            print("\n--- Prompt ---")
            print(prompt)

        answer_text = None
        used_model = None
        latency_s = None
        if not args.dry_run and config is not None:
            resp = generate_response(prompt, config)
            answer_text = resp.text
            used_model = resp.model
            latency_s = resp.latency_s
            print(f"\n--- Gemini Response ({used_model}, {latency_s:.2f}s) ---")
            print(answer_text)

        outputs.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "question": case["question"],
                "expected_behavior": case["expected_behavior"],
                "retrieved": [
                    {
                        "chunk_id": h.chunk.chunk_id,
                        "source_file": h.chunk.source_file,
                        "doc_type": h.chunk.doc_type,
                        "section": h.chunk.section,
                        "score": h.score,
                    }
                    for h in hits
                ],
                "model": used_model,
                "latency_s": latency_s,
                "response": answer_text,
            }
        )

    print("=" * 88)
    print(f"Evaluated {len(outputs)} expert audit cases.")
    if args.save_report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {args.save_report}")


if __name__ == "__main__":
    main()
