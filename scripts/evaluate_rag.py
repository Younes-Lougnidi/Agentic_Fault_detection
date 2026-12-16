"""Evaluate BM25F RAG retrieval with Recall@3, Recall@5, Recall@10, Hit@k, and MRR@10.

Usage:
    uv run python scripts/evaluate_rag.py
    uv run python scripts/evaluate_rag.py --verbose
    uv run python scripts/evaluate_rag.py --ks 3 5 10 --save-report eval/eval_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.bm25 import BM25FIndex
from rag.embedder import resolve_embedder
from rag.llm import load_dotenv
from rag.pipeline import DiagnosticRAGPipeline
from rag.reranker import resolve_reranker


def evaluate(
    retriever: BM25FIndex | DiagnosticRAGPipeline,
    ground_truth_path: Path,
    ks: list[int] = [3, 5, 10],
    *,
    profile: str = "balanced",
) -> dict[str, Any]:
    index = retriever.index if isinstance(retriever, DiagnosticRAGPipeline) else retriever
    gt_payload = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = gt_payload["queries"]
    max_k = max(ks)

    # Verify all ground-truth chunk IDs exist in the loaded index
    valid_ids = {c.chunk_id for c in index.chunks}
    missing_ids: list[tuple[str, str]] = []
    for item in queries:
        for cid in item["relevant_chunk_ids"]:
            if cid not in valid_ids:
                missing_ids.append((item["id"], cid))
    if missing_ids:
        raise ValueError(f"Ground truth contains chunk_ids not found in index: {missing_ids}")

    chunk_recalls: dict[int, list[float]] = {k: [] for k in ks}
    chunk_hits: dict[int, list[float]] = {k: [] for k in ks}
    doc_recalls: dict[int, list[float]] = {k: [] for k in ks}
    mrr_scores: list[float] = []

    by_category: dict[str, dict[int, list[float]]] = defaultdict(lambda: {k: [] for k in ks})
    per_query: list[dict[str, Any]] = []

    for item in queries:
        qid = item["id"]
        category = item.get("category", "general")
        query_text = item["query"]
        rel_chunks = set(item["relevant_chunk_ids"])
        rel_files = set(item.get("relevant_source_files", []))

        if isinstance(retriever, DiagnosticRAGPipeline):
            results = retriever.search(query_text, top_k=max_k, profile=profile, use_cache=False)  # type: ignore[arg-type]
        else:
            results = retriever.search(query_text, top_k=max_k)
        retrieved_chunk_ids = [r.chunk.chunk_id for r in results]
        retrieved_files = [r.chunk.source_file for r in results]

        # MRR@max_k
        rr = 0.0
        for rank, cid in enumerate(retrieved_chunk_ids, start=1):
            if cid in rel_chunks:
                rr = 1.0 / rank
                break
        mrr_scores.append(rr)

        q_metrics: dict[str, Any] = {
            "id": qid,
            "category": category,
            "query": query_text,
            "relevant_chunk_ids": sorted(rel_chunks),
            "top_retrieved": retrieved_chunk_ids[:max_k],
            "mrr": round(rr, 4),
            "recall_at_k": {},
            "doc_recall_at_k": {},
        }

        for k in ks:
            top_k_chunks = set(retrieved_chunk_ids[:k])
            top_k_files = set(retrieved_files[:k])

            c_recall = len(rel_chunks & top_k_chunks) / len(rel_chunks) if rel_chunks else 1.0
            c_hit = 1.0 if (rel_chunks & top_k_chunks) else 0.0
            d_recall = len(rel_files & top_k_files) / len(rel_files) if rel_files else 1.0

            chunk_recalls[k].append(c_recall)
            chunk_hits[k].append(c_hit)
            doc_recalls[k].append(d_recall)
            by_category[category][k].append(c_recall)

            q_metrics["recall_at_k"][f"@{k}"] = round(c_recall * 100.0, 2)
            q_metrics["doc_recall_at_k"][f"@{k}"] = round(d_recall * 100.0, 2)

        q_metrics["missed_at_max_k"] = sorted(rel_chunks - set(retrieved_chunk_ids[:max_k]))
        per_query.append(q_metrics)

    n = max(len(queries), 1)
    summary = {
        "num_queries": len(queries),
        "num_indexed_chunks": index.num_docs,
        "ks": ks,
        "chunk_recall_pct": {f"Recall@{k}": round(sum(chunk_recalls[k]) / n * 100.0, 2) for k in ks},
        "chunk_hit_rate_pct": {f"Hit@{k}": round(sum(chunk_hits[k]) / n * 100.0, 2) for k in ks},
        "document_recall_pct": {f"DocRecall@{k}": round(sum(doc_recalls[k]) / n * 100.0, 2) for k in ks},
        f"MRR@{max_k}_pct": round(sum(mrr_scores) / n * 100.0, 2),
        "by_category_recall_pct": {
            cat: {f"Recall@{k}": round(sum(vals) / len(vals) * 100.0, 2) for k, vals in k_map.items()}
            for cat, k_map in sorted(by_category.items())
        },
        "per_query": per_query,
    }
    return summary


def print_summary(report: dict[str, Any], *, verbose: bool = False) -> None:
    ks = report["ks"]
    max_k = max(ks)
    print("=" * 78)
    print("OCP BM25F RAG EVALUATION REPORT")
    print("=" * 78)
    print(f"Indexed chunks : {report['num_indexed_chunks']}")
    print(f"Eval queries   : {report['num_queries']}")
    print("-" * 78)
    print("OVERALL RETRIEVAL METRICS (%)")
    for k in ks:
        r_pct = report["chunk_recall_pct"][f"Recall@{k}"]
        h_pct = report["chunk_hit_rate_pct"][f"Hit@{k}"]
        d_pct = report["document_recall_pct"][f"DocRecall@{k}"]
        print(f"  Recall@{k:<2d} : {r_pct:6.2f}%   |  Hit@{k:<2d} : {h_pct:6.2f}%   |  DocRecall@{k:<2d} : {d_pct:6.2f}%")
    print(f"  MRR@{max_k:<2d}    : {report[f'MRR@{max_k}_pct']:6.2f}%")

    print("-" * 78)
    print("CHUNK RECALL@K BY CATEGORY (%)")
    header = f"  {'Category':22s}" + "".join(f"{'Recall@' + str(k):>12s}" for k in ks)
    print(header)
    for cat, metrics in report["by_category_recall_pct"].items():
        row = f"  {cat:22s}" + "".join(f"{metrics[f'Recall@{k}']:11.2f}%" for k in ks)
        print(row)

    misses = [q for q in report["per_query"] if q["recall_at_k"][f"@{ks[0]}"] < 100.0]
    if verbose or misses:
        print("-" * 78)
        title = "PER-QUERY DETAILS (ALL)" if verbose else f"QUERIES WITH Recall@{ks[0]} < 100% ({len(misses)})"
        print(title)
        rows = report["per_query"] if verbose else misses
        for q in rows:
            rec_str = "  ".join(f"R@{k}={q['recall_at_k'][f'@{k}']:5.1f}%" for k in ks)
            print(f"  {q['id']} [{q['category']}] {rec_str} | MRR={q['mrr']:.2f}")
            print(f"      Query    : {q['query']}")
            print(f"      Expected : {q['relevant_chunk_ids']}")
            print(f"      Top-{ks[0]}    : {q['top_retrieved'][:ks[0]]}")
            if q["missed_at_max_k"]:
                print(f"      Missed@{max_k}: {q['missed_at_max_k']}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25F RAG Recall@k against ground truth")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=ROOT / "eval" / "ground_truth.json",
        help="Path to ground truth JSON file",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=ROOT / "data" / "bm25_index.json",
        help="Path to persisted BM25F index JSON",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[3, 5, 10],
        help="Cutoffs k for Recall@k (default: 3 5 10)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print every query result")
    parser.add_argument(
        "--profile",
        choices=["fast", "balanced", "accurate"],
        default="balanced",
        help="Digital Twin retrieval profile (default: balanced)",
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Optional path to save JSON evaluation output (e.g., eval/eval_results.json)",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    embedder = resolve_embedder()
    reranker = resolve_reranker()

    if args.index.exists():
        pipeline = DiagnosticRAGPipeline.from_index_file(
            args.index,
            embedder=embedder,
            reranker=reranker,
        )
    else:
        pipeline = DiagnosticRAGPipeline.from_directories(
            ROOT / "Datasheets",
            ROOT / "knowledge_base",
            save_index_to=args.index,
            reranker=reranker,
        )

    print(f"Evaluating Digital Twin retrieval (mode={pipeline.retrieval_mode}, profile={args.profile})")
    report = evaluate(pipeline, args.ground_truth, ks=sorted(set(args.ks)), profile=args.profile)
    print_summary(report, verbose=args.verbose)

    if args.save_report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report -> {args.save_report}")


if __name__ == "__main__":
    main()
