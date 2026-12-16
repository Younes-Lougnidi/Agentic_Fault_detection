"""Build the Digital Twin Hybrid Index (BM25F lexical + Ollama bge-m3 dense vectors).

Usage:
    uv run python scripts/build_index.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.embedder import resolve_embedder
from rag.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_MAX_CHUNK_SIZE
from rag.llm import load_dotenv
from rag.pipeline import DiagnosticRAGPipeline


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Build the OCP Digital Twin Hybrid Index (BM25F + Ollama bge-m3 dense vectors)"
    )
    parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=DEFAULT_MAX_CHUNK_SIZE,
        help=f"Maximum characters per chunk (default: {DEFAULT_MAX_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Overlap in characters when splitting oversized chunks (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=None,
        help="Override KB_EMBED_MODEL (default: bge-m3)",
    )
    parser.add_argument(
        "--embed-url",
        type=str,
        default=None,
        help="Override KB_EMBED_URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Rebuild lexical BM25F index only (when Ollama is offline)",
    )
    args = parser.parse_args()

    datasheets_dir = ROOT / "Datasheets"
    kb_dir = ROOT / "knowledge_base"
    index_path = ROOT / "data" / "bm25_index.json"
    vector_index_path = ROOT / "data" / "vector_index.npz"

    embedder = None
    if not args.skip_embeddings:
        candidate = resolve_embedder(model=args.embed_model, url=args.embed_url)
        if candidate.is_available():
            embedder = candidate
            print(f"Embedding corpus via Ollama ({embedder.base_url}, model={embedder.model}) ...")
        else:
            print(
                f"WARNING: Ollama not reachable at {candidate.base_url} — building BM25F index only.\n"
                f"Start Ollama, run `ollama pull {candidate.model}`, and re-run `uv run python scripts/build_index.py` "
                f"to generate {vector_index_path}."
            )

    pipeline = DiagnosticRAGPipeline.from_directories(
        datasheets_dir=datasheets_dir,
        knowledge_base_dir=kb_dir,
        save_index_to=index_path,
        max_chunk_size=args.max_chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedder=embedder,
        save_vector_index_to=vector_index_path if embedder is not None else None,
    )

    chunks = pipeline.index.chunks
    by_doc_type = Counter(c.doc_type for c in chunks)
    by_equipment = Counter(c.equipment_id for c in chunks)
    lens = [len(c.content) for c in chunks]

    print(
        f"Built BM25F index with {len(chunks)} chunks "
        f"(max_chunk_size={args.max_chunk_size}, actual max={max(lens)} chars, avg={sum(lens)//len(lens)} chars) "
        f"-> {index_path}"
    )
    if pipeline.vector_index is not None and pipeline.vector_index.is_ready:
        print(
            f"Built Dense Vector index (ollama:{pipeline.vector_index.model}, "
            f"{len(pipeline.vector_index.chunk_ids)} x {pipeline.vector_index.dim} dims) "
            f"-> {vector_index_path}"
        )
    print("\nChunks by doc_type:")
    for k, v in sorted(by_doc_type.items()):
        print(f"  - {k}: {v}")
    print("\nChunks by equipment_id:")
    for k, v in sorted(by_equipment.items()):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
