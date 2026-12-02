"""
evaluation/metrics.py

Pure, deterministic metric functions used by `evaluation/run_eval.py` and
covered by `tests/test_eval_metrics.py`.

Relevance is defined by evidence phrases (see gold_dataset.json), so the same
labels work for any chunking: a retrieved chunk is relevant when it comes from
the evidence's source and contains the evidence phrase.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


def norm(text: str) -> str:
    return " ".join((text or "").lower().replace("­", "").split()).replace("ﬁ", "fi").replace("ﬂ", "fl")


def matches(evidence: dict, source: str, text: str) -> bool:
    src = (source or "").lower()
    want = evidence["source"].lower()
    return (src.startswith(want) or want in src) and norm(evidence["contains"]) in norm(text)


def relevance_vector(retrieved: Sequence[dict], evidence: List[dict]) -> List[List[int]]:
    """For each retrieved {source, text}, the indices of the evidence items it satisfies."""
    return [[i for i, ev in enumerate(evidence) if matches(ev, r["source"], r["text"])] for r in retrieved]


def precision_at_k(rel: List[List[int]], k: int) -> float:
    top = rel[:k]
    return sum(1 for r in top if r) / k if k else 0.0


def recall_at_k(rel: List[List[int]], k: int, n_evidence: int) -> float:
    if n_evidence == 0:
        return 0.0
    covered = {i for r in rel[:k] for i in r}
    return len(covered) / n_evidence


def reciprocal_rank(rel: List[List[int]]) -> float:
    for i, r in enumerate(rel, 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rel: List[List[int]], k: int, n_evidence: int) -> float:
    """Binary-gain NDCG; a chunk only gains for evidence not already covered above it."""
    seen: set = set()
    dcg = 0.0
    for i, r in enumerate(rel[:k], 1):
        new = set(r) - seen
        if new:
            dcg += 1.0 / math.log2(i + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, n_evidence) + 1))
    return dcg / ideal if ideal else 0.0


def keyword_correctness(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 1.0
    a = norm(answer)
    return sum(1 for kw in keywords if norm(kw) in a) / len(keywords)


def citation_correctness(citations: List[dict], evidence: List[dict]) -> float:
    """Share of cited chunks that are gold-relevant. 0 if nothing is cited."""
    if not citations:
        return 0.0
    ok = sum(1 for c in citations if any(matches(ev, c["source"], c["text"]) for ev in evidence))
    return ok / len(citations)


def context_relevance(context: List[dict], evidence: List[dict]) -> float:
    if not context:
        return 0.0
    return sum(1 for c in context if any(matches(ev, c["source"], c["text"]) for ev in evidence)) / len(context)


def mean(values: Sequence[float]) -> float:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return 0.0
    idx = min(len(vals) - 1, max(0, int(round(p / 100 * (len(vals) - 1)))))
    return vals[idx]


def summarize_retrieval(rows: List[dict], k: int) -> Dict[str, float]:
    answerable = [r for r in rows if r["n_evidence"]]
    return {
        f"P@{k}": round(mean([r[f"P@{k}"] for r in answerable]), 3),
        f"R@{k}": round(mean([r[f"R@{k}"] for r in answerable]), 3),
        "R@1": round(mean([r["R@1"] for r in answerable]), 3),
        "MRR": round(mean([r["MRR"] for r in answerable]), 3),
        f"NDCG@{k}": round(mean([r[f"NDCG@{k}"] for r in answerable]), 3),
        "p50_ms": round(percentile([r["ms"] for r in rows], 50), 1),
        "p95_ms": round(percentile([r["ms"] for r in rows], 95), 1),
        "n": len(answerable),
    }
