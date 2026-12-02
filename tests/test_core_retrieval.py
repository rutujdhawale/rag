"""Fusion math, dedup, diversity, reranking, context packing, retriever stats."""

import pytest

from core.index import Chunk, Embedder, HybridIndex
from core.retrieval import (Reranker, RetrievalOptions, Retriever, ScoredChunk, diversify,
                            remove_near_duplicates, rrf_fuse, select_context, weighted_fuse)
from storage.db import Database
from tests.fakes import fake_embed, fake_rerank


def sc(text, source="a.txt", score=1.0, rerank=None, tokens=None, i=0):
    ch = Chunk(id=f"{source}:{i}", document_id=source, source=source, page=None, ordinal=i, text=text,
               token_count=tokens if tokens is not None else len(text.split()), file_type="txt")
    return ScoredChunk(ch, score, rerank_score=rerank)


def test_rrf_rewards_agreement():
    s = rrf_fuse([[1, 2, 3], [3, 1, 4]], [1.0, 1.0], k=60)
    assert s[1] > s[3] > s[2] and s[1] > s[4]
    assert s[1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_weights_shift_ranking():
    s = rrf_fuse([[1], [2]], [0.9, 0.1])
    assert s[1] > s[2]


def test_weighted_fuse_normalizes_scales():
    dense = {1: 0.9, 2: 0.1}
    sparse = {1: 0.0, 2: 50.0}  # BM25 scale much larger
    s = weighted_fuse([dense, sparse], [0.5, 0.5])
    assert s[1] == pytest.approx(0.5) and s[2] == pytest.approx(0.5)


def test_near_duplicates_removed():
    base = "the transmission control protocol guarantees ordered reliable delivery of bytes between two hosts"
    items = [sc(base, i=0), sc(base + " always", i=1), sc("udp is a connectionless datagram protocol for speed", i=2)]
    kept, removed = remove_near_duplicates(items, 0.6)
    assert removed == 1 and len(kept) == 2


def test_diversify_caps_per_source_and_backfills():
    items = [sc(f"t{i}", source="a.txt", i=i) for i in range(5)] + [sc("x", source="b.txt", i=9)]
    out = diversify(items, max_per_source=2, k=4)
    assert [c.chunk.source for c in out].count("a.txt") <= 3
    assert "b.txt" in [c.chunk.source for c in out]
    assert len(out) == 4


def test_select_context_respects_budget_and_keeps_best():
    items = [sc("a", tokens=500, rerank=5), sc("b", tokens=500, rerank=4, i=1), sc("c", tokens=500, rerank=3, i=2)]
    picked, st = select_context(items, token_budget=1100)
    assert len(picked) == 2 and st["dropped_budget"] == 1
    big = [sc("huge", tokens=5000, rerank=5)]
    picked, _ = select_context(big, token_budget=300)
    assert len(picked) == 1  # best chunk always kept


def test_select_context_drops_low_relevance():
    items = [sc("a", rerank=6), sc("b", rerank=-9, i=1)]
    picked, st = select_context(items, 3000, min_rerank_score=-6)
    assert len(picked) == 1 and st["dropped_low_relevance"] == 1


def test_reranker_unavailable_returns_none():
    r = Reranker("does/not-exist-model", device="cpu")
    r.available = False
    assert r.score("q", ["t"]) is None


@pytest.fixture
def retriever(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "net.txt").write_text(
        "TCP is a reliable connection-oriented transport protocol with retransmission. " * 4 +
        "\n\n" + "UDP is a fast connectionless protocol without retransmission used in gaming. " * 4,
        encoding="utf-8")
    (data / "ml.txt").write_text("Gradient descent minimizes a loss function by following the gradient. " * 6,
                                 encoding="utf-8")
    db = Database(tmp_path / "t.db")
    idx = HybridIndex(db, Embedder(db, "fake", encode_fn=fake_embed), tmp_path / "idx", 200, 20)
    idx.sync(data)
    return Retriever(idx, Reranker(score_fn=fake_rerank))


@pytest.mark.parametrize("fusion", ["rrf", "weighted"])
def test_retrieve_end_to_end(retriever, fusion):
    stages = []
    res = retriever.retrieve(["gradient descent loss"], RetrievalOptions(top_k=3, fusion=fusion),
                             on_stage=stages.append)
    assert stages == ["SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL", "RERANKING CONTEXT"]
    assert res.chunks[0].chunk.source == "ml.txt"
    assert res.chunks[0].rerank_score is not None
    for key in ("search_ms", "fusion_ms", "rerank_ms", "candidates", "returned", "dense_hits", "sparse_hits"):
        assert key in res.stats
    scores = [c.rerank_score for c in res.chunks]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_without_rerank_skips_stage(retriever):
    stages = []
    res = retriever.retrieve("tcp reliable", RetrievalOptions(top_k=2, rerank=False), on_stage=stages.append)
    assert "RERANKING CONTEXT" not in stages
    assert all(c.rerank_score is None for c in res.chunks)


def test_retrieve_source_filter(retriever):
    res = retriever.retrieve("protocol", RetrievalOptions(top_k=5, sources=["ml"]))
    assert res.chunks and all(c.chunk.source == "ml.txt" for c in res.chunks)


def test_multi_query_merges(retriever):
    res = retriever.retrieve(["tcp retransmission", "gradient descent"], RetrievalOptions(top_k=4, rerank=False))
    assert {c.chunk.source for c in res.chunks} == {"net.txt", "ml.txt"}
    assert res.stats["queries"] == 2


def test_blend_rerank_weights():
    from core.index import Chunk
    from core.retrieval import ScoredChunk, blend_rerank

    def sc(i, rr):
        c = ScoredChunk(chunk=Chunk(id=f"c{i}", document_id="d", source="s", text=f"t{i}", page=None,
                                    ordinal=i, token_count=1, file_type="txt"), score=1.0 / (i + 1))
        c.rerank_score = rr
        return c

    pool = [sc(0, 1.0), sc(1, 5.0), sc(2, 0.0)]  # hybrid order c0, c1, c2
    assert [c.chunk.id for c in blend_rerank(pool, 1.0)] == ["c1", "c0", "c2"]
    assert [c.chunk.id for c in blend_rerank(pool, 0.0)] == ["c0", "c1", "c2"]
    # 0.5: c0 (hybrid 1, rerank 2) and c1 (hybrid 2, rerank 1) tie; stable sort keeps hybrid order
    assert [c.chunk.id for c in blend_rerank(pool, 0.5)][2] == "c2"
