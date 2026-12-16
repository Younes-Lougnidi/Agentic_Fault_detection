"""CLI script to ingest all OEM datasheets and knowledge base files into a BM25F index."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_MAX_CHUNK_SIZE
from rag.pipeline import DiagnosticRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the OCP BM25F index")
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
    args = parser.parse_args()

    datasheets_dir = ROOT / "Datasheets"
    kb_dir = ROOT / "knowledge_base"
    index_path = ROOT / "data" / "bm25_index.json"

    pipeline = DiagnosticRAGPipeline.from_directories(
        datasheets_dir=datasheets_dir,
        knowledge_base_dir=kb_dir,
        save_index_to=index_path,
        max_chunk_size=args.max_chunk_size,
        chunk_overlap=args.chunk_overlap,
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
    print("\nChunks by doc_type:")
    for k, v in sorted(by_doc_type.items()):
        print(f"  - {k}: {v}")
    print("\nChunks by equipment_id:")
    for k, v in sorted(by_equipment.items()):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
