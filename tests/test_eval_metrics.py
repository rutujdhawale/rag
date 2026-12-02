import json
from pathlib import Path

import pytest

from evaluation import metrics as M

EV = [{"source": "net", "contains": "three-way handshake"}, {"source": "ai", "contains": "turing test"}]


def r(source, text):
    return {"source": source, "text": text}


def test_matching_is_whitespace_and_case_insensitive():
    assert M.matches(EV[0], "Net notes.pdf", "uses   Three-Way\nHandshake to connect")
    assert not M.matches(EV[0], "ai.pdf", "three-way handshake")


def test_ranking_metrics():
    retrieved = [r("x", "nothing"), r("net.pdf", "a three-way handshake"), r("ai.pdf", "the turing test")]
    rel = M.relevance_vector(retrieved, EV)
    assert M.precision_at_k(rel, 3) == pytest.approx(2 / 3)
    assert M.recall_at_k(rel, 2, 2) == 0.5 and M.recall_at_k(rel, 3, 2) == 1.0
    assert M.reciprocal_rank(rel) == 0.5
    ideal = 1 + 1 / __import__("math").log2(3)
    got = 1 / __import__("math").log2(3) + 1 / 2
    assert M.ndcg_at_k(rel, 3, 2) == pytest.approx(got / ideal)


def test_ndcg_does_not_reward_redundant_hits():
    rel = [[0], [0], [0]]
    assert M.ndcg_at_k(rel, 3, 1) == 1.0
    assert M.ndcg_at_k(rel, 3, 2) < 1.0


def test_answer_metrics():
    assert M.keyword_correctness("It was proposed in 1950 by Turing", ["turing", "1950"]) == 1.0
    assert M.keyword_correctness("no", ["turing", "1950"]) == 0.0
    cites = [{"source": "ai.pdf", "text": "The Turing Test ..."}, {"source": "x", "text": "y"}]
    assert M.citation_correctness(cites, EV) == 0.5
    assert M.citation_correctness([], EV) == 0.0
    assert M.context_relevance(cites, EV) == 0.5


def test_percentile_and_mean():
    assert M.percentile([1, 2, 3, 4, 100], 50) == 3
    assert M.mean([]) == 0.0


def test_gold_dataset_is_well_formed():
    data = json.loads((Path(__file__).parent.parent / "evaluation" / "gold_dataset.json").read_text(encoding="utf-8"))
    types = {it["type"] for it in data["items"]}
    assert types == {"simple", "multi_doc", "multi_step", "ambiguous", "no_answer", "follow_up"}
    ids = [it["id"] for it in data["items"]]
    assert len(ids) == len(set(ids))
    for it in data["items"]:
        assert it["question"].strip()
        assert bool(it.get("expect_not_found")) == (it["type"] == "no_answer")
        assert it["evidence"] or it.get("expect_not_found")
        if it["type"] == "follow_up":
            assert it["history"]
