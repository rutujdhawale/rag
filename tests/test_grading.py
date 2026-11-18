"""
tests/test_grading.py

Unit tests for document grading, heuristic fast-path, and senior-dev requery logic:
- Grading relevant documents
- Grading off-topic / irrelevant documents
- Grading empty documents
- Heuristic fast-path relevance detection
- Lenient LLM parsing and graceful failure handling
- Senior-dev requery gating (should_requery)
- Best-candidate accumulator across retries
"""

import pytest
from langchain_core.documents import Document

from pipeline.graph import (
    GraphState,
    _format_context,
    _check_heuristic_relevance,
    _deduplicate_and_merge,
    should_requery,
    route_after_grading,
    make_grade_node,
    make_rewrite_node,
    MAX_RETRIES,
)


@pytest.fixture
def sample_relevant_docs():
    return [
        Document(
            page_content="The Turing test, originally called the imitation game by Alan Turing in 1950, is a test of a machine's ability to exhibit intelligent behavior.",
            metadata={"source": "AI-Intro.pdf", "chunk_index": 0},
        ),
        Document(
            page_content="Turing proposed that a human evaluator would judge natural language conversations between a human and a machine.",
            metadata={"source": "AI-Intro.pdf", "chunk_index": 1},
        ),
    ]


@pytest.fixture
def sample_irrelevant_docs():
    return [
        Document(
            page_content="Baking a chocolate cake requires 200g of dark cocoa powder, flour, sugar, and fresh unsalted butter.",
            metadata={"source": "recipes.txt", "chunk_index": 0},
        ),
        Document(
            page_content="Preheat the kitchen oven to 180 degrees Celsius before greasing the cake baking pan.",
            metadata={"source": "recipes.txt", "chunk_index": 1},
        ),
    ]


# ---------------------------------------------------------------------------
# Heuristic & Context Formatting Tests
# ---------------------------------------------------------------------------
def test_format_context_empty():
    assert _format_context([]) == "(no chunks retrieved)"


def test_format_context_attribution(sample_relevant_docs):
    context = _format_context(sample_relevant_docs)
    assert "[Passage 1 | AI-Intro.pdf]" in context
    assert "imitation game" in context
    assert "[Passage 2 | AI-Intro.pdf]" in context


def test_heuristic_relevance_accepts_strong_overlap(sample_relevant_docs):
    q = "What is the Turing test imitation game for machine intelligence?"
    verdict = _check_heuristic_relevance(q, sample_relevant_docs)
    assert verdict is True


def test_heuristic_relevance_rejects_empty():
    assert _check_heuristic_relevance("any question", []) is False


def test_heuristic_relevance_inconclusive_for_unmatched(sample_irrelevant_docs):
    q = "How does TCP handshake establish reliable connections?"
    # When tokens don't overlap, heuristic returns None or False
    verdict = _check_heuristic_relevance(q, sample_irrelevant_docs)
    assert verdict is not True


# ---------------------------------------------------------------------------
# Accumulator Tests
# ---------------------------------------------------------------------------
def test_accumulator_deduplicates_and_preserves():
    doc1 = Document(page_content="Alpha content", metadata={"source": "doc1.pdf", "chunk_index": 0})
    doc2 = Document(page_content="Beta content", metadata={"source": "doc1.pdf", "chunk_index": 1})
    doc1_dup = Document(page_content="Alpha content duplicate", metadata={"source": "doc1.pdf", "chunk_index": 0})
    doc3 = Document(page_content="Gamma content", metadata={"source": "doc2.pdf", "chunk_index": 0})

    merged = _deduplicate_and_merge(existing_docs=[doc1, doc2], new_docs=[doc1_dup, doc3])
    assert len(merged) == 3
    sources_and_chunks = [(d.metadata["source"], d.metadata["chunk_index"]) for d in merged]
    assert len(sources_and_chunks) == len(set(sources_and_chunks))


# ---------------------------------------------------------------------------
# Grading Node Unit Tests
# ---------------------------------------------------------------------------
def test_grade_node_empty_documents():
    grade_node = make_grade_node()
    state: GraphState = {
        "question": "What is AI?",
        "original_question": "What is AI?",
        "documents": [],
        "best_documents": [],
        "is_relevant": False,
        "retry_count": 0,
        "query_history": [],
        "requery_reason": None,
        "answer": "",
    }
    result = grade_node(state)
    assert result["is_relevant"] is False
    assert result["requery_reason"] is not None


def test_grade_node_with_heuristic_relevance(sample_relevant_docs):
    grade_node = make_grade_node()
    state: GraphState = {
        "question": "What is the Turing test imitation game?",
        "original_question": "What is the Turing test imitation game?",
        "documents": sample_relevant_docs,
        "best_documents": sample_relevant_docs,
        "is_relevant": False,
        "retry_count": 0,
        "query_history": [],
        "requery_reason": None,
        "answer": "",
    }
    result = grade_node(state)
    assert result["is_relevant"] is True


def test_grade_node_graceful_llm_failure(sample_irrelevant_docs, monkeypatch):
    import pipeline.graph as pg

    # Simulate LLM raising an unexpected network exception during grading
    def mock_failing_llm(*args, **kwargs):
        raise ConnectionError("Simulated LLM network disconnect")

    monkeypatch.setattr(pg, "call_llm_with_fallback", mock_failing_llm)

    grade_node = pg.make_grade_node()
    state: GraphState = {
        "question": "A completely unrelated theoretical question",
        "original_question": "A completely unrelated theoretical question",
        "documents": sample_irrelevant_docs,
        "best_documents": [],
        "is_relevant": False,
        "retry_count": 0,
        "query_history": [],
        "requery_reason": None,
        "answer": "",
    }

    # Should not raise exception; defaults safely to relevant
    result = grade_node(state)
    assert result["is_relevant"] is True


# ---------------------------------------------------------------------------
# Senior-Dev Gating (should_requery & route_after_grading) Tests
# ---------------------------------------------------------------------------
def test_should_requery_skips_when_relevant():
    state: GraphState = {
        "question": "q",
        "original_question": "q",
        "documents": [],
        "best_documents": [],
        "is_relevant": True,
        "retry_count": 0,
        "query_history": ["q"],
        "requery_reason": None,
        "answer": "",
    }
    assert should_requery(state) is False
    assert route_after_grading(state) == "generate"


def test_should_requery_stops_at_max_retries():
    state: GraphState = {
        "question": "q",
        "original_question": "q",
        "documents": [],
        "best_documents": [],
        "is_relevant": False,
        "retry_count": MAX_RETRIES,
        "query_history": ["q", "q_rewritten"],
        "requery_reason": "Not found",
        "answer": "",
    }
    assert should_requery(state) is False
    assert route_after_grading(state) == "generate"


def test_should_requery_prevents_cyclic_queries():
    state: GraphState = {
        "question": "repeated_query",
        "original_question": "orig",
        "documents": [],
        "best_documents": [],
        "is_relevant": False,
        "retry_count": 1,
        "query_history": ["orig", "repeated_query", "repeated_query"],
        "requery_reason": "Not found",
        "answer": "",
    }
    assert should_requery(state) is False
    assert route_after_grading(state) == "generate"


def test_should_requery_triggers_when_needed():
    state: GraphState = {
        "question": "initial_query",
        "original_question": "initial_query",
        "documents": [],
        "best_documents": [],
        "is_relevant": False,
        "retry_count": 0,
        "query_history": ["initial_query"],
        "requery_reason": "No relevant info found",
        "answer": "",
    }
    assert should_requery(state) is True
    assert route_after_grading(state) == "rewrite_query"
