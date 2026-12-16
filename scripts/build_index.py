"""CLI script to ingest all OEM datasheets and knowledge base files into a BM25F index."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.pipeline import DiagnosticRAGPipeline


def main() -> None:
    datasheets_dir = ROOT / "Datasheets"
    kb_dir = ROOT / "knowledge_base"
    index_path = ROOT / "data" / "bm25_index.json"

    pipeline = DiagnosticRAGPipeline.from_directories(
        datasheets_dir=datasheets_dir,
        knowledge_base_dir=kb_dir,
        save_index_to=index_path,
    )

    chunks = pipeline.index.chunks
    by_doc_type = Counter(c.doc_type for c in chunks)
    by_equipment = Counter(c.equipment_id for c in chunks)

    print(f"Built BM25F index with {len(chunks)} chunks -> {index_path}")
    print("\nChunks by doc_type:")
    for k, v in sorted(by_doc_type.items()):
        print(f"  - {k}: {v}")
    print("\nChunks by equipment_id:")
    for k, v in sorted(by_equipment.items()):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
