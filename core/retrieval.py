"""
core/retrieval.py

Retrieval pipeline over a `HybridIndex`:

    query(s) -> dense + sparse candidate pools (fetch_k each)
             -> fusion (RRF or min-max weighted)
             -> near-duplicate removal (shingle Jaccard)
             -> optional cross-encoder rerank
             -> per-source diversity cap
             -> top_k
    then `select_context` packs chunks into a token budget.

Every step records real counts and timings in `RetrievalResult.stats`.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from core.index import Chunk, HybridIndex
from core.textutil import jaccard, shingles

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None


@dataclass
class RetrievalOptions:
    top_k: int = 5
    fetch_k: int = 20
    fusion: str = "rrf"  # "rrf" | "weighted"
    semantic_weight: float = 0.6
    keyword_weight: float = 0.4
    rrf_k: int = 60
    rerank: bool = True
    rerank_pool: int = 20
    # 1.0 = order purely by cross-encoder score; lower values fuse the cross-encoder
    # rank with the hybrid rank (reciprocal-rank blend), so a weak reranker cannot
    # override strong lexical/semantic agreement. Tuned in EVALUATION.md.
    rerank_weight: float = 0.5
    dedup_threshold: float = 0.85
    max_chunks_per_source: int = 3
    sources: Optional[List[str]] = None
    file_types: Optional[List[str]] = None
    pages: Optional[tuple] = None


@dataclass
class RetrievalResult:
    chunks: List[ScoredChunk]
    stats: Dict[str, float | int | str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------
def rrf_fuse(ranked_lists: Sequence[List[int]], weights: Sequence[float], k: int = 60
             ) -> Dict[int, float]:
    """Weighted Reciprocal Rank Fusion: sum_i w_i / (k + rank_i)."""
    scores: Dict[int, float] = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, idx in enumerate(lst, 1):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    return scores


def _minmax(values: Dict[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {i: 1.0 for i in values}
    return {i: (v - lo) / (hi - lo) for i, v in values.items()}


def weighted_fuse(score_maps: Sequence[Dict[int, float]], weights: Sequence[float]
                  ) -> Dict[int, float]:
    """Min-max normalise each retriever's scores, then take the weighted sum."""
    out: Dict[int, float] = {}
    for scores, w in zip(score_maps, weights):
        for idx, v in _minmax(scores).items():
            out[idx] = out.get(idx, 0.0) + w * v
    return out


def remove_near_duplicates(items: List[ScoredChunk], threshold: float) -> tuple[List[ScoredChunk], int]:
    kept: List[ScoredChunk] = []
    kept_sh: List[set] = []
    removed = 0
    for it in items:
        sh = shingles(it.chunk.text)
        if any(jaccard(sh, other) >= threshold for other in kept_sh):
            removed += 1
            continue
        kept.append(it)
        kept_sh.append(sh)
    return kept, removed


def diversify(items: List[ScoredChunk], max_per_source: int, k: int) -> List[ScoredChunk]:
    """Cap chunks per source, back-filling from the remainder if fewer than k remain."""
    if max_per_source <= 0:
        return items[:k]
    counts: Dict[str, int] = {}
    picked, overflow = [], []
    for it in items:
        c = counts.get(it.chunk.source, 0)
        if c < max_per_source:
            picked.append(it)
            counts[it.chunk.source] = c + 1
        else:
            overflow.append(it)
        if len(picked) >= k:
            break
    if len(picked) < k:
        picked.extend(overflow[: k - len(picked)])
    return picked[:k]


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------
class Reranker:
    """Lazy cross-encoder (local, offline-capable)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str = "auto", score_fn: Optional[Callable[[str, List[str]], List[float]]] = None):
        self.model_name = model_name
        self.device = device
        self._score_fn = score_fn
        self._model = None
        self._lock = threading.Lock()
        self.available = True
        self.error: Optional[str] = None
        # (query, chunk text) -> score. The corrective re-search and repeat questions
        # rescore mostly the same passages; this skips the cross-encoder for those.
        self._cache: "OrderedDict[tuple, float]" = OrderedDict()
        self.cache_size = 4096
        self.cache_hits = 0

    def _load(self) -> bool:
        if self._score_fn is not None or self._model is not None:
            return True
        if not self.available:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                from sentence_transformers import CrossEncoder

                device = self.device
                if device == "auto":
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = CrossEncoder(self.model_name, device=device, max_length=512)
                return True
            except Exception as exc:  # model not cached / no network
                self.available = False
                self.error = f"{type(exc).__name__}: {exc}"
                logger.warning("reranker unavailable: %s", self.error)
                return False

    def clear_cache(self) -> None:
        self._cache.clear()
        self.cache_hits = 0

    def score(self, query: str, texts: List[str]) -> Optional[List[float]]:
        if not texts:
            return []
        if not self._load():
            return None
        keys = [(query, t) for t in texts]
        out: List[Optional[float]] = [self._cache.get(k) for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        self.cache_hits += len(texts) - len(todo)
        if todo:
            batch = [texts[i] for i in todo]
            if self._score_fn is not None:
                fresh = [float(x) for x in self._score_fn(query, batch)]
            else:
                fresh = [float(x) for x in np.asarray(self._model.predict(
                    [(query, t) for t in batch], batch_size=32, show_progress_bar=False)).ravel()]
            for i, v in zip(todo, fresh):
                out[i] = v
                self._cache[keys[i]] = v
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return [float(v) for v in out]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, index: HybridIndex, reranker: Optional[Reranker] = None):
        self.index = index
        self.reranker = reranker

    def retrieve(self, queries: Sequence[str] | str, opts: RetrievalOptions,
                 rerank_query: Optional[str] = None,
                 on_stage: Optional[Callable[[str], None]] = None) -> RetrievalResult:
        """Retrieve for one or more query variants (multi-query) and merge.

        `on_stage` is called with the real stage name right before that step runs.
        """
        stage = on_stage or (lambda s: None)
        if isinstance(queries, str):
            queries = [queries]
        queries = [q for q in queries if q and q.strip()]
        stats: Dict[str, float | int | str] = {"queries": len(queries), "fusion": opts.fusion,
                                               "index_chunks": self.index.size}
        if not queries or not self.index.size:
            stats.update(candidates=0, returned=0)
            return RetrievalResult([], stats)

        allowed = self.index.allowed_indices(opts.sources, opts.file_types, opts.pages)
        if allowed is not None:
            stats["filtered_pool"] = len(allowed)

        stage("SEARCHING KNOWLEDGE BASE")
        t = time.perf_counter()
        dense_lists, sparse_lists, dense_maps, sparse_maps = [], [], [], []
        for q in queries:
            d = self.index.dense_search(q, opts.fetch_k, allowed=allowed)
            s = self.index.sparse_search(q, opts.fetch_k, allowed=allowed)
            dense_lists.append([i for i, _ in d])
            sparse_lists.append([i for i, _ in s])
            dense_maps.append(dict(d))
            sparse_maps.append(dict(s))
        stats["search_ms"] = round((time.perf_counter() - t) * 1000, 1)
        dense_hits = set().union(*map(set, dense_lists))
        sparse_hits = set().union(*map(set, sparse_lists))
        stats.update(dense_hits=len(dense_hits), sparse_hits=len(sparse_hits),
                     overlap=len(dense_hits & sparse_hits))

        # Fuse each query variant, then merge variants with RRF over the fused lists.
        stage("HYBRID RETRIEVAL")
        t = time.perf_counter()
        sw, kw = opts.semantic_weight, opts.keyword_weight
        per_query: List[List[int]] = []
        fused_scores: Dict[int, float] = {}
        for dl, sl, dm, sm in zip(dense_lists, sparse_lists, dense_maps, sparse_maps):
            if opts.fusion == "weighted":
                f = weighted_fuse([dm, sm], [sw, kw])
            else:
                f = rrf_fuse([dl, sl], [sw, kw], opts.rrf_k)
            ordered = sorted(f, key=f.get, reverse=True)
            per_query.append(ordered)
            for i in ordered:
                fused_scores[i] = max(fused_scores.get(i, 0.0), f[i])
        if len(per_query) > 1:
            merged = rrf_fuse(per_query, [1.0] * len(per_query), opts.rrf_k)
            order = sorted(merged, key=merged.get, reverse=True)
            final_scores = merged
        else:
            order = per_query[0]
            final_scores = fused_scores

        def rank_in(lst, i):
            return lst.index(i) + 1 if i in lst else None

        cands = [
            ScoredChunk(
                chunk=self.index.chunks[i], score=float(final_scores[i]),
                dense_rank=rank_in(dense_lists[0], i), sparse_rank=rank_in(sparse_lists[0], i),
                dense_score=dense_maps[0].get(i), sparse_score=sparse_maps[0].get(i),
            )
            for i in order
        ]
        stats["candidates"] = len(cands)
        cands, removed = remove_near_duplicates(cands, opts.dedup_threshold)
        stats["near_duplicates_removed"] = removed
        stats["fusion_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # Rerank the pool (bounded) with the cross-encoder.
        stats["reranked"] = 0
        if opts.rerank and self.reranker is not None and cands:
            stage("RERANKING CONTEXT")
            t = time.perf_counter()
            pool = cands[: max(opts.rerank_pool, opts.top_k)]
            scores = self.reranker.score(rerank_query or queries[0], [c.chunk.text for c in pool])
            if scores is not None:
                for c, s in zip(pool, scores):
                    c.rerank_score = s
                pool = blend_rerank(pool, opts.rerank_weight, opts.rrf_k)
                cands = pool
                stats["reranked"] = len(pool)
            else:
                stats["rerank_error"] = self.reranker.error or "unavailable"
            stats["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)

        final = diversify(cands, opts.max_chunks_per_source, opts.top_k)
        stats["returned"] = len(final)
        stats["sources"] = len({c.chunk.source for c in final})
        return RetrievalResult(final, stats)


# ---------------------------------------------------------------------------
# Context selection
# ---------------------------------------------------------------------------
def blend_rerank(pool: List[ScoredChunk], weight: float, k: int = 60) -> List[ScoredChunk]:
    """Reorder a reranked pool. `pool` is in hybrid order and every item has a
    rerank_score. weight=1 sorts by rerank score; otherwise ranks are fused."""
    if weight >= 1.0:
        return sorted(pool, key=lambda c: c.rerank_score, reverse=True)
    by_rerank = sorted(range(len(pool)), key=lambda i: pool[i].rerank_score, reverse=True)
    rr = {i: r for r, i in enumerate(by_rerank, 1)}
    w = max(0.0, weight)
    key = {i: w / (k + rr[i]) + (1 - w) / (k + i + 1) for i in range(len(pool))}
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: key[i], reverse=True)]


def select_context(chunks: List[ScoredChunk], token_budget: int,
                   min_rerank_score: Optional[float] = None) -> tuple[List[ScoredChunk], dict]:
    """Greedy pack by rank into a token budget; drop chunks below a rerank floor.

    The best chunk is always kept (truncation is left to the prompt builder) so
    a single long chunk never produces an empty context.
    """
    picked, used, dropped_low, dropped_budget = [], 0, 0, 0
    for i, c in enumerate(chunks):
        if (min_rerank_score is not None and c.rerank_score is not None
                and c.rerank_score < min_rerank_score and i > 0):
            dropped_low += 1
            continue
        cost = c.chunk.token_count + 12  # header overhead
        if used + cost > token_budget and picked:
            dropped_budget += 1
            continue
        picked.append(c)
        used += cost
    return picked, {"context_tokens": used, "context_chunks": len(picked),
                    "dropped_low_relevance": dropped_low, "dropped_budget": dropped_budget}
