"""Hybrid Retrieval Engine: Pre-Filter -> Dense Vector + BM25F -> RRF -> SimHash Dedup -> Cross-Encoder Rerank.

Incorporates the full retrieval architecture of PdM-Digital-Twin cleanly onto the OCP BM25F corpus:
1. Contextual dense vector index (`data/vector_index.npz` + `data/vector_meta.json`) via Ollama `bge-m3`.
2. Reciprocal Rank Fusion (RRF, k=60) combining dense cosine ranks + multi-field BM25F ranks.
3. 64-bit 3-shingle SimHash near-duplicate grouping (`dup_group`) + collapse preferring named equipment.
4. Optional cross-encoder reranking (`BAAI/bge-reranker-v2-m3`) governed by `fast` / `balanced` / `accurate`
   latency budgets with automatic graceful degradation.
5. Digit- & negation-guarded semantic cache (`min_similarity=0.97`, exact number/negation signature) so
   queries like "NK80-160 bearing kit" and "NK80-250 bearing kit" never collide in cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import numpy as np

from rag.bm25 import BM25FIndex
from rag.embedder import Embedder, embed_context, normalize_vectors
from rag.models import DocumentChunk, SearchFilter, SearchResult
from rag.reranker import Reranker
from rag.tokenizer import tokenize

log = logging.getLogger("ocp.rag.hybrid")

SearchProfile = Literal["fast", "balanced", "accurate"]

_WORD_RE = re.compile(r"[\w°/.-]+", re.UNICODE)
_SIMPLE_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DIGIT_RE = re.compile(r"\d")
_NEGATION_WORDS = frozenset({"not", "no", "without", "never", "except", "excluding", "non", "pas", "sans", "jamais"})

MIN_TOKENS_FOR_NEAR_DUP = 30
DEFAULT_SIMHASH_MAX_DISTANCE = 3
DEFAULT_RRF_K = 60
DEFAULT_VECTOR_WEIGHT = 1.0
DEFAULT_LEXICAL_WEIGHT = 1.0
DEFAULT_ASSET_BOOST = 1.15
DEFAULT_POST_RERANK_ASSET_BOOST = 1.15


@dataclass(frozen=True)
class ProfileConfig:
    budget_ms: int
    candidates: int
    rerank_limit: int


DEFAULT_PROFILES: dict[SearchProfile, ProfileConfig] = {
    "fast": ProfileConfig(budget_ms=100, candidates=30, rerank_limit=0),
    "balanced": ProfileConfig(budget_ms=600, candidates=40, rerank_limit=15),
    "accurate": ProfileConfig(budget_ms=2500, candidates=60, rerank_limit=30),
}


def query_signature(text: str) -> tuple[str, ...]:
    """Exact digit & negation guard for semantic caching.

    Prevents near-identical dense embeddings with different equipment IDs or numbers
    (e.g., 'NK80-160' vs 'NK80-250', 'MG160MA' vs 'MG180MB') from colliding in cache.
    """
    words = {w.lower().strip(".,?:;()") for w in _WORD_RE.findall(text)}
    return tuple(sorted(w for w in words if _DIGIT_RE.search(w) or w in _NEGATION_WORDS))


def simhash64(text: str) -> int:
    """64-bit SimHash over 3-word shingles for near-duplicate chunk detection."""
    words = _SIMPLE_WORD_RE.findall(text.lower())
    shingles = [" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))]
    digests = b"".join(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest() for s in shingles)
    bits = np.unpackbits(np.frombuffer(digests, dtype=np.uint8), bitorder="little").reshape(-1, 64)
    packed = np.packbits(bits.sum(axis=0) * 2 > len(shingles), bitorder="little").tobytes()[::-1]
    return int.from_bytes(packed, "big", signed=False)


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_dup_groups(
    chunks: list[DocumentChunk],
    *,
    max_distance: int = DEFAULT_SIMHASH_MAX_DISTANCE,
) -> dict[str, int]:
    """Assign each chunk a near-duplicate group id using 64-bit SimHash."""
    groups: dict[str, int] = {}
    exact_map: dict[int, int] = {}
    long_entries: list[tuple[int, int]] = []  # (simhash, group_id)
    next_group = 1

    for chunk in chunks:
        words = _SIMPLE_WORD_RE.findall(chunk.content.lower())
        h = simhash64(chunk.content)
        grp = exact_map.get(h)
        if grp is None and len(words) >= MIN_TOKENS_FOR_NEAR_DUP:
            for prev_h, prev_g in long_entries:
                if hamming_distance(h, prev_h) <= max_distance:
                    grp = prev_g
                    break
        if grp is None:
            grp = next_group
            next_group += 1
        groups[chunk.chunk_id] = grp
        exact_map.setdefault(h, grp)
        if len(words) >= MIN_TOKENS_FOR_NEAR_DUP:
            long_entries.append((h, grp))

    return groups


def reciprocal_rank_fusion(
    rankings: list[tuple[list[tuple[str, float]], float]],
    *,
    k: int = DEFAULT_RRF_K,
) -> dict[str, float]:
    """Reciprocal Rank Fusion (RRF): combines incompatible BM25 and cosine scales via rank."""
    scores: dict[str, float] = {}
    for ranking, weight in rankings:
        if weight <= 0:
            continue
        for rank, (chunk_id, _) in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (weight / (k + rank + 1))
    return scores


@dataclass
class _CacheEntry:
    vector: np.ndarray
    signature: tuple[str, ...]
    results: list[SearchResult]
    created: float


class SemanticCache:
    """Thread-safe LRU + TTL semantic retrieval cache guarded by exact digit/negation signatures."""

    def __init__(self, max_size: int = 500, ttl_s: float = 600.0, min_similarity: float = 0.97) -> None:
        self._max_size = max_size
        self._ttl_s = ttl_s
        self._min_sim = min_similarity
        self._scopes: OrderedDict[str, list[_CacheEntry]] = OrderedDict()
        self._count = 0
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, scope: str, vector: np.ndarray, sig: tuple[str, ...]) -> list[SearchResult] | None:
        now = time.monotonic()
        with self._lock:
            entries = self._scopes.get(scope)
            if entries:
                fresh = [e for e in entries if now - e.created < self._ttl_s]
                self._count -= len(entries) - len(fresh)
                self._scopes[scope] = fresh
                candidates = [e for e in fresh if e.signature == sig]
                if candidates:
                    matrix = np.stack([e.vector for e in candidates])
                    sims = matrix @ vector
                    best_idx = int(np.argmax(sims))
                    if float(sims[best_idx]) >= self._min_sim:
                        self.hits += 1
                        self._scopes.move_to_end(scope)
                        return [r.model_copy(deep=True) for r in candidates[best_idx].results]
            self.misses += 1
            return None

    def put(self, scope: str, vector: np.ndarray, sig: tuple[str, ...], results: list[SearchResult]) -> None:
        with self._lock:
            self._scopes.setdefault(scope, []).append(
                _CacheEntry(
                    vector=vector.copy(),
                    signature=sig,
                    results=[r.model_copy(deep=True) for r in results],
                    created=time.monotonic(),
                )
            )
            self._scopes.move_to_end(scope)
            self._count += 1
            while self._count > self._max_size and self._scopes:
                _, evicted = self._scopes.popitem(last=False)
                self._count -= len(evicted)

    def clear(self) -> None:
        with self._lock:
            self._scopes.clear()
            self._count = 0


class DenseVectorIndex:
    """Compact numpy L2-normalized dense vector store persisted as `.npz` + `.json` metadata."""

    def __init__(
        self,
        *,
        chunk_ids: list[str] | None = None,
        vectors: np.ndarray | None = None,
        provider: str = "",
        model: str = "",
        dim: int = 0,
    ) -> None:
        self.chunk_ids: list[str] = chunk_ids or []
        self.vectors: np.ndarray = (
            normalize_vectors(vectors)
            if vectors is not None and len(vectors) > 0
            else np.empty((0, dim), dtype=np.float32)
        )
        self.provider = provider
        self.model = model
        self.dim = int(self.vectors.shape[1]) if self.vectors.size else dim
        self._id_to_row: dict[str, int] = {cid: i for i, cid in enumerate(self.chunk_ids)}

    @property
    def is_ready(self) -> bool:
        return len(self.chunk_ids) > 0 and self.vectors.size > 0

    @classmethod
    def build(cls, chunks: list[DocumentChunk], embedder: Embedder) -> "DenseVectorIndex":
        texts = [embed_context(c) for c in chunks]
        vecs = embedder.embed_documents(texts)
        return cls(
            chunk_ids=[c.chunk_id for c in chunks],
            vectors=vecs,
            provider=getattr(embedder, "provider", "ollama"),
            model=embedder.model,
            dim=vecs.shape[1] if vecs.size else embedder.dim,
        )

    def save(self, npz_path: Path) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = npz_path.with_suffix(".meta.json")
        np.savez_compressed(npz_path, vectors=self.vectors)
        meta = {
            "version": "1.0",
            "provider": self.provider,
            "model": self.model,
            "dim": self.dim,
            "num_vectors": len(self.chunk_ids),
            "chunk_ids": self.chunk_ids,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, npz_path: Path) -> "DenseVectorIndex":
        meta_path = npz_path.with_suffix(".meta.json")
        if not npz_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Dense vector index files not found at {npz_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            vectors = data["vectors"].astype(np.float32)
        return cls(
            chunk_ids=list(meta["chunk_ids"]),
            vectors=vectors,
            provider=meta.get("provider", ""),
            model=meta.get("model", ""),
            dim=int(meta.get("dim", vectors.shape[1] if vectors.size else 0)),
        )

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 40,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Exact pre-filtered cosine similarity scan (optimal below ~20k chunks)."""
        if not self.is_ready:
            return []
        q = normalize_vectors(query_vector)
        if q.shape[0] != self.dim:
            raise ValueError(f"Query vector dim {q.shape[0]} != index dim {self.dim}")

        if allowed_chunk_ids is not None:
            rows = [self._id_to_row[cid] for cid in allowed_chunk_ids if cid in self._id_to_row]
            if not rows:
                return []
            sub_vecs = self.vectors[rows]
            scores = sub_vecs @ q
            k = min(top_k, len(rows))
            top_local = np.argsort(-scores)[:k]
            return [(self.chunk_ids[rows[int(i)]], round(float(scores[int(i)]), 6)) for i in top_local]

        scores = self.vectors @ q
        k = min(top_k, len(self.chunk_ids))
        top_rows = np.argsort(-scores)[:k]
        return [(self.chunk_ids[int(i)], round(float(scores[int(i)]), 6)) for i in top_rows]


@dataclass
class HybridSearchMeta:
    mode: str  # "hybrid+rerank", "hybrid", "bm25_only"
    profile: SearchProfile
    cached: bool = False
    degraded: list[str] = field(default_factory=list)
    candidates: int = 0
    reranked: int = 0
    latency_ms: float = 0.0


class HybridRetriever:
    """Orchestrates BM25F + Dense Vector RRF + SimHash Dedup + Cross-Encoder Rerank + Semantic Cache."""

    def __init__(
        self,
        bm25_index: BM25FIndex,
        *,
        vector_index: DenseVectorIndex | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
        asset_boost: float = DEFAULT_ASSET_BOOST,
        cache_enabled: bool = True,
    ) -> None:
        self.bm25 = bm25_index
        self.vector_index = vector_index
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight
        self.asset_boost = asset_boost
        self.cache = SemanticCache() if cache_enabled else None

        self._chunk_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in bm25_index.chunks}
        self._dup_groups: dict[str, int] = compute_dup_groups(bm25_index.chunks)
        # Build canonical equipment_id -> equipment_id lookup (Digital Twin `named_assets` pattern)
        self._equipment_tags: dict[str, str] = {}
        for chunk in bm25_index.chunks:
            if chunk.equipment_id and chunk.equipment_id != "general":
                canon = chunk.equipment_id.lower()
                self._equipment_tags[canon] = canon
                # Also map standalone 8-digit Grundfos product numbers belonging strictly to this asset
                for alias in chunk.equipment_aliases:
                    if alias.isdigit() and len(alias) >= 7:
                        self._equipment_tags[alias] = canon
        self._rerank_ms_per_doc: float = 12.0
        self._rerank_warned: float = float("-inf")
        self.last_meta: HybridSearchMeta | None = None

    def extract_named_equipment(self, query: str) -> set[str]:
        """Auto-detect named plant equipment in a query (Digital Twin `named_assets` rule)."""
        found: set[str] = set()
        for tok in tokenize(query, expand_query=False):
            eq = self._equipment_tags.get(tok)
            if eq:
                found.add(eq)
        return found

    @property
    def dense_active(self) -> bool:
        return (
            self.vector_index is not None
            and self.vector_index.is_ready
            and self.embedder is not None
            and (self.vector_index.dim == self.embedder.dim or self.embedder.dim == 0)
        )

    def _allowed_chunk_ids(self, search_filter: SearchFilter | None) -> set[str] | None:
        if search_filter is None:
            return None
        return {
            c.chunk_id
            for c in self.bm25.chunks
            if self.bm25._matches_filter(c, search_filter)
        }

    def _scope_key(
        self,
        *,
        top_k: int,
        profile: SearchProfile,
        search_filter: SearchFilter | None,
        equipment_boost: list[str] | None,
        use_vector: bool,
        use_rerank: bool,
    ) -> str:
        raw = json.dumps(
            {
                "n": self.bm25.num_docs,
                "v": self.vector_index.model if self.vector_index else "",
                "k": top_k,
                "p": profile,
                "f": search_filter.model_dump() if search_filter else None,
                "b": sorted(equipment_boost or []),
                "uv": use_vector,
                "ur": use_rerank,
            },
            sort_keys=True,
        )
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()

    def _collapse_near_duplicates(
        self,
        hits: list[SearchResult],
        boosted_equipment: set[str],
    ) -> list[SearchResult]:
        """Keep one representative per SimHash dup_group, preferring boosted equipment."""
        chosen: dict[int, SearchResult] = {}
        order: list[int] = []
        for hit in hits:
            grp = self._dup_groups.get(hit.chunk.chunk_id)
            if grp is None:
                uniq_key = hash(hit.chunk.chunk_id)
                chosen[uniq_key] = hit
                order.append(uniq_key)
                continue
            cur = chosen.get(grp)
            if cur is None:
                chosen[grp] = hit
                order.append(grp)
                continue
            if cur.chunk.equipment_id == hit.chunk.equipment_id:
                # Same asset & manual (e.g., summary vs detailed page): keep distinct sections
                uniq_key = hash(hit.chunk.chunk_id)
                chosen[uniq_key] = hit
                order.append(uniq_key)
                continue

            hit_preferred = hit.chunk.equipment_id.lower() in boosted_equipment
            cur_preferred = cur.chunk.equipment_id.lower() in boosted_equipment

            if hit_preferred and not cur_preferred:
                also = list(cur.also_in)
                if cur.chunk.equipment_id not in also and cur.chunk.equipment_id != hit.chunk.equipment_id:
                    also.append(cur.chunk.equipment_id)
                hit.also_in = also
                hit.score = max(hit.score, cur.score)
                chosen[grp] = hit
            else:
                if hit.chunk.equipment_id not in cur.also_in and hit.chunk.equipment_id != cur.chunk.equipment_id:
                    cur.also_in.append(hit.chunk.equipment_id)
        return [chosen[k] for k in order]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        equipment_boost: list[str] | None = None,
        profile: SearchProfile = "balanced",
        use_vector: bool = True,
        use_rerank: bool = True,
        use_cache: bool = True,
        extra_query_variants: list[str] | None = None,
    ) -> list[SearchResult]:
        """Run hybrid retrieval (BM25F + Dense RRF + SimHash collapse + optional cross-encoder rerank)."""
        started = time.perf_counter()
        cfg = DEFAULT_PROFILES[profile]
        deadline = started + (cfg.budget_ms / 1000.0)
        degraded: list[str] = []

        if not query.strip() or not self.bm25.chunks:
            self.last_meta = HybridSearchMeta(mode="empty", profile=profile)
            return []

        boost_set = {e.lower() for e in (equipment_boost or [])} | self.extract_named_equipment(query)
        effective_boost = sorted(boost_set) or None
        allowed_ids = self._allowed_chunk_ids(search_filter)
        if allowed_ids is not None and not allowed_ids:
            self.last_meta = HybridSearchMeta(mode="filtered_empty", profile=profile)
            return []

        # 1. Embed query (and optional query variants) if dense index + embedder are active
        q_vecs: list[np.ndarray] = []
        primary_q_vec: np.ndarray | None = None
        can_vector = use_vector and self.dense_active
        if can_vector and self.embedder is not None:
            queries = [query, *(extra_query_variants or [])]
            try:
                q_vecs = [self.embedder.embed_query(q) for q in queries]
                primary_q_vec = q_vecs[0]
            except Exception as exc:
                log.warning("Dense query embedding failed; falling back to BM25F only: %s", exc)
                degraded.append("vector search unavailable")
                can_vector = False
        elif use_vector and self.embedder is not None and (self.vector_index is None or not self.vector_index.is_ready):
            degraded.append("vector index not built")

        # 2. Signature-guarded semantic cache lookup
        cache_scope: str | None = None
        sig: tuple[str, ...] | None = None
        cacheable = (
            use_cache
            and self.cache is not None
            and primary_q_vec is not None
            and can_vector
        )
        if cacheable and primary_q_vec is not None and self.cache is not None:
            cache_scope = self._scope_key(
                top_k=top_k,
                profile=profile,
                search_filter=search_filter,
                equipment_boost=equipment_boost,
                use_vector=can_vector,
                use_rerank=use_rerank and cfg.rerank_limit > 0 and self.reranker is not None,
            )
            sig = query_signature(query)
            cached_hits = self.cache.get(cache_scope, primary_q_vec, sig)
            if cached_hits is not None:
                self.last_meta = HybridSearchMeta(
                    mode="cached",
                    profile=profile,
                    cached=True,
                    candidates=len(cached_hits),
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )
                return cached_hits

        # 3. Lexical BM25F search
        cand_k = max(cfg.candidates, top_k * 3)
        bm25_hits = self.bm25.search(
            query,
            top_k=cand_k,
            search_filter=search_filter,
            equipment_boost=effective_boost,
        )
        bm25_by_id: dict[str, SearchResult] = {h.chunk.chunk_id: h for h in bm25_hits}
        lexical_ranking: list[tuple[str, float]] = [(h.chunk.chunk_id, h.score) for h in bm25_hits]
        lexical_rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(lexical_ranking)}

        # 4. Dense vector search + Reciprocal Rank Fusion (RRF)
        vector_rank_map: dict[str, int] = {}
        vector_score_map: dict[str, float] = {}
        if can_vector and self.vector_index is not None and q_vecs:
            vec_rankings: list[list[tuple[str, float]]] = [
                self.vector_index.search(v, top_k=cand_k, allowed_chunk_ids=allowed_ids)
                for v in q_vecs
            ]
            for idx, (cid, sc) in enumerate(vec_rankings[0]):
                vector_rank_map[cid] = idx + 1
                vector_score_map[cid] = sc

            rankings: list[tuple[list[tuple[str, float]], float]] = [
                (vr, self.vector_weight) for vr in vec_rankings
            ]
            rankings.append((lexical_ranking, self.lexical_weight))
            fused_scores = reciprocal_rank_fusion(rankings, k=self.rrf_k)
            ordered_ids = sorted(fused_scores, key=lambda cid: -fused_scores[cid])[:cand_k]
            mode = "hybrid"
        else:
            fused_scores = {h.chunk.chunk_id: h.score for h in bm25_hits}
            ordered_ids = [h.chunk.chunk_id for h in bm25_hits[:cand_k]]
            mode = "bm25_only"

        # 5. Hydrate SearchResult objects + apply soft equipment boost
        candidates: list[SearchResult] = []
        for cid in ordered_ids:
            chunk = self._chunk_by_id.get(cid)
            if chunk is None:
                continue
            bm25_hit = bm25_by_id.get(cid)
            score = fused_scores[cid]
            if boost_set and mode == "hybrid":
                eq_low = chunk.equipment_id.lower()
                if eq_low in boost_set:
                    score *= self.asset_boost
                elif eq_low == "general":
                    score *= (1.0 + (self.asset_boost - 1.0) * 0.7)

            candidates.append(
                SearchResult(
                    chunk=chunk,
                    score=round(score, 6),
                    matched_terms=bm25_hit.matched_terms if bm25_hit else [],
                    field_scores=bm25_hit.field_scores if bm25_hit else {},
                    lexical_rank=lexical_rank_map.get(cid),
                    vector_rank=vector_rank_map.get(cid),
                    vector_score=vector_score_map.get(cid),
                    fused_score=round(score, 6) if mode == "hybrid" else None,
                    dup_group=self._dup_groups.get(cid),
                )
            )
        candidates.sort(key=lambda r: -r.score)

        # 6. Collapse SimHash near-duplicates (preferring named/boosted equipment)
        candidates = self._collapse_near_duplicates(candidates, boost_set)

        # 7. Optional cross-encoder reranking within latency budget
        reranked_count = 0
        wants_rerank = use_rerank and cfg.rerank_limit > 0 and self.reranker is not None
        if wants_rerank and self.reranker is not None and len(candidates) >= 2:
            remaining_ms = (deadline - time.perf_counter()) * 1000.0
            fits = int(max(0.0, remaining_ms - 5.0) / max(self._rerank_ms_per_doc, 1.0))
            n = min(cfg.rerank_limit, len(candidates), max(fits, 0))
            if n < min(cfg.rerank_limit, len(candidates)):
                degraded.append(f"rerank limited to {n} docs by {cfg.budget_ms}ms budget")
            if n >= 2:
                try:
                    t_rr = time.perf_counter()
                    head = candidates[:n]
                    docs = [embed_context(h.chunk) for h in head]
                    rr_scores = self.reranker.score(query, docs)
                    elapsed_rr = (time.perf_counter() - t_rr) * 1000.0
                    self._rerank_ms_per_doc = 0.8 * self._rerank_ms_per_doc + 0.2 * (elapsed_rr / n)
                    for h, sc in zip(head, rr_scores, strict=True):
                        h.rerank_score = round(float(sc), 6)
                        h.score = h.rerank_score
                    if boost_set:
                        head.sort(
                            key=lambda h: -(
                                h.score
                                * (
                                    DEFAULT_POST_RERANK_ASSET_BOOST
                                    if h.chunk.equipment_id.lower() in boost_set
                                    else 1.0
                                )
                            )
                        )
                    else:
                        head.sort(key=lambda h: -h.score)
                    candidates = [*head, *candidates[n:]]
                    reranked_count = n
                    mode = f"{mode}+rerank"
                except Exception as exc:
                    now_m = time.monotonic()
                    if now_m - self._rerank_warned >= 30.0:
                        log.warning("Cross-encoder reranking failed; keeping pre-rerank order: %s", exc)
                        self._rerank_warned = now_m
                    degraded.append("reranker unavailable")

        final_hits = candidates[:top_k]
        if cacheable and not degraded and cache_scope and primary_q_vec is not None and sig is not None and self.cache:
            self.cache.put(cache_scope, primary_q_vec, sig, final_hits)

        self.last_meta = HybridSearchMeta(
            mode=mode,
            profile=profile,
            cached=False,
            degraded=degraded,
            candidates=len(candidates),
            reranked=reranked_count,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return final_hits
