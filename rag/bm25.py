"""Pure-Python Multi-Field Okapi BM25+ (BM25F-style) Retrieval Engine.

Features:
- Multi-field weighted scoring across `content`, `title_section`, `equipment`, and `keywords`
- Okapi BM25+ lower-bound delta prevents long technical specs/tables from being over-penalized
- Metadata filtering (equipment_id/aliases, equipment_type, doc_type, section substring)
- Zero external search-library dependencies; fast, deterministic, JSON-serializable index
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rag.models import DocumentChunk, SearchFilter, SearchResult
from rag.tokenizer import tokenize


@dataclass(frozen=True)
class FieldWeights:
    """Field boost weights for BM25F-style scoring."""

    content: float = 1.0
    title_section: float = 2.0
    equipment: float = 2.8
    keywords: float = 1.6


class BM25FIndex:
    """Multi-field Okapi BM25+ inverted index for industrial diagnostic RAG."""

    FIELDS: tuple[str, ...] = ("content", "title_section", "equipment", "keywords")

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
        weights: FieldWeights | None = None,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.weights = weights or FieldWeights()

        self.chunks: list[DocumentChunk] = []
        # Per-field token frequencies for each document
        self._doc_field_tfs: dict[str, list[dict[str, int]]] = {f: [] for f in self.FIELDS}
        self._doc_field_lens: dict[str, list[int]] = {f: [] for f in self.FIELDS}
        self._avg_field_lens: dict[str, float] = {f: 1.0 for f in self.FIELDS}
        # Corpus-wide document frequency (union across all fields per doc)
        self._df: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        # Inverted posting list: term -> set of doc indices
        self._postings: dict[str, list[int]] = {}

    @property
    def num_docs(self) -> int:
        return len(self.chunks)

    def _extract_field_tokens(self, chunk: DocumentChunk) -> dict[str, list[str]]:
        equipment_text = " ".join([chunk.equipment_id, *chunk.equipment_aliases, chunk.equipment_type])
        title_section_text = f"{chunk.title} {chunk.section}"
        keywords_text = " ".join(chunk.keywords)
        return {
            "content": tokenize(chunk.content, expand_query=False),
            "title_section": tokenize(title_section_text, expand_query=False),
            "equipment": tokenize(equipment_text, expand_query=False),
            "keywords": tokenize(keywords_text, expand_query=False),
        }

    def build(self, chunks: list[DocumentChunk]) -> "BM25FIndex":
        """Build the inverted index and IDF statistics from a list of DocumentChunks."""
        self.chunks = list(chunks)
        self._doc_field_tfs = {f: [] for f in self.FIELDS}
        self._doc_field_lens = {f: [] for f in self.FIELDS}
        self._df = {}
        postings_sets: dict[str, set[int]] = {}

        for doc_idx, chunk in enumerate(self.chunks):
            field_tokens = self._extract_field_tokens(chunk)
            doc_vocab: set[str] = set()
            for f in self.FIELDS:
                toks = field_tokens[f]
                tf = dict(Counter(toks))
                self._doc_field_tfs[f].append(tf)
                self._doc_field_lens[f].append(len(toks))
                doc_vocab.update(tf.keys())

            for term in doc_vocab:
                self._df[term] = self._df.get(term, 0) + 1
                postings_sets.setdefault(term, set()).add(doc_idx)

        n = max(len(self.chunks), 1)
        for f in self.FIELDS:
            lens = self._doc_field_lens[f]
            non_zero = [l for l in lens if l > 0]
            self._avg_field_lens[f] = (sum(non_zero) / len(non_zero)) if non_zero else 1.0

        # Robertson-Sparck Jones IDF with smoothing (always positive)
        self._idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }
        self._postings = {term: sorted(idxs) for term, idxs in postings_sets.items()}
        return self

    def _matches_filter(self, chunk: DocumentChunk, search_filter: SearchFilter | None) -> bool:
        if search_filter is None:
            return True

        if search_filter.doc_types:
            if chunk.doc_type not in search_filter.doc_types:
                return False

        if search_filter.equipment_types:
            if chunk.equipment_type not in search_filter.equipment_types:
                return False

        if search_filter.equipment_ids:
            wanted = {e.lower() for e in search_filter.equipment_ids}
            chunk_eqs = {chunk.equipment_id.lower(), *(a.lower() for a in chunk.equipment_aliases)}
            if not (wanted & chunk_eqs):
                return False

        if search_filter.sections_contain:
            sec_low = chunk.section.lower()
            if not any(sub.lower() in sec_low for sub in search_filter.sections_contain):
                return False

        return True

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        expand_query: bool = True,
        equipment_boost: list[str] | None = None,
    ) -> list[SearchResult]:
        """Rank chunks using Multi-Field Okapi BM25+.

        Args:
            query: Natural-language or keyword search query.
            top_k: Maximum number of results to return.
            search_filter: Optional hard metadata filter.
            expand_query: Whether to apply high-precision industrial synonym expansion.
            equipment_boost: Optional list of equipment IDs (e.g., ['MG160MA', 'NK80-250'])
                that receive a soft multiplicative score boost (1.25x) without excluding
                general standards/playbooks.
        """
        if not self.chunks or not query.strip():
            return []

        raw_q_tokens = tokenize(query, expand_query=False)
        q_tokens = tokenize(query, expand_query=expand_query)
        if not q_tokens:
            return []

        # Down-weight expanded synonyms slightly relative to explicit query terms
        raw_set = set(raw_q_tokens)
        q_term_weights: dict[str, float] = {}
        for tok in q_tokens:
            base = 1.0 if tok in raw_set else 0.45
            q_term_weights[tok] = max(q_term_weights.get(tok, 0.0), base)

        # Candidate generation via inverted postings
        candidate_idxs: set[int] = set()
        for term in q_term_weights:
            candidate_idxs.update(self._postings.get(term, ()))

        if not candidate_idxs:
            return []

        boost_set = {e.lower() for e in (equipment_boost or [])}
        weight_map = {
            "content": self.weights.content,
            "title_section": self.weights.title_section,
            "equipment": self.weights.equipment,
            "keywords": self.weights.keywords,
        }

        scored: list[SearchResult] = []
        for doc_idx in candidate_idxs:
            chunk = self.chunks[doc_idx]
            if not self._matches_filter(chunk, search_filter):
                continue

            total_score = 0.0
            field_totals: dict[str, float] = {f: 0.0 for f in self.FIELDS}
            matched: list[str] = []

            for term, q_w in q_term_weights.items():
                idf = self._idf.get(term)
                if idf is None:
                    continue

                term_hit = False
                for f in self.FIELDS:
                    tf = self._doc_field_tfs[f][doc_idx].get(term, 0)
                    if tf == 0:
                        continue
                    term_hit = True
                    dl = self._doc_field_lens[f][doc_idx]
                    avgdl = self._avg_field_lens[f]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    bm25_plus = idf * (((tf * (self.k1 + 1.0)) / denom) + self.delta)
                    contrib = q_w * weight_map[f] * bm25_plus
                    field_totals[f] += contrib
                    total_score += contrib

                if term_hit:
                    matched.append(term)

            if total_score <= 0.0:
                continue

            # Optional soft boost for chunks belonging to the active machine's OEM datasheets
            if boost_set:
                chunk_eqs = {chunk.equipment_id.lower(), *(a.lower() for a in chunk.equipment_aliases)}
                if boost_set & chunk_eqs:
                    total_score *= 1.25

            scored.append(
                SearchResult(
                    chunk=chunk,
                    score=round(total_score, 4),
                    matched_terms=sorted(set(matched)),
                    field_scores={k: round(v, 4) for k, v in field_totals.items() if v > 0},
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def save(self, index_path: Path) -> None:
        """Persist the BM25 index (chunks + parameters) to a portable JSON file."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "params": {
                "k1": self.k1,
                "b": self.b,
                "delta": self.delta,
                "weights": {
                    "content": self.weights.content,
                    "title_section": self.weights.title_section,
                    "equipment": self.weights.equipment,
                    "keywords": self.weights.keywords,
                },
            },
            "chunks": [c.model_dump() for c in self.chunks],
        }
        index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path) -> "BM25FIndex":
        """Load a persisted JSON index and rebuild fast in-memory postings."""
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        params = payload["params"]
        w = params["weights"]
        index = cls(
            k1=params["k1"],
            b=params["b"],
            delta=params["delta"],
            weights=FieldWeights(
                content=w["content"],
                title_section=w["title_section"],
                equipment=w["equipment"],
                keywords=w["keywords"],
            ),
        )
        chunks = [DocumentChunk.model_validate(c) for c in payload["chunks"]]
        return index.build(chunks)
