"""
tests/test_llm_resilience.py

Unit tests for LLM resilience and graceful API failure handling:
- Exponential backoff retry on transient errors (429, timeouts)
- Switching to fallback provider on primary failure
- Graceful extractive degradation when all providers fail
- Non-crashing default fallback behavior
"""

import pytest
from langchain_core.documents import Document

from pipeline.llm import (
    retry_with_backoff,
    _build_extractive_fallback_answer,
    call_llm_with_fallback,
    generate_answer,
)


def test_retry_with_backoff_succeeds_first_attempt():
    calls = []

    def mock_success():
        calls.append(1)
        return "result_ok"

    res = retry_with_backoff(mock_success, max_retries=2, base_delay=0.01)
    assert res == "result_ok"
    assert len(calls) == 1


def test_retry_with_backoff_retries_transient_error():
    attempts = []

    def mock_flaky():
        attempts.append(len(attempts) + 1)
        if len(attempts) < 2:
            raise RuntimeError("429 Too Many Requests: Rate limit reached")
        return "recovered"

    res = retry_with_backoff(mock_flaky, max_retries=2, base_delay=0.01)
    assert res == "recovered"
    assert len(attempts) == 2


def test_retry_with_backoff_raises_after_exhaustion():
    def mock_failing():
        raise RuntimeError("503 Service Unavailable")

    with pytest.raises(RuntimeError) as exc_info:
        retry_with_backoff(mock_failing, max_retries=2, base_delay=0.01)

    assert "503" in str(exc_info.value)


def test_extractive_fallback_generation():
    docs = [
        Document(
            page_content="Phase Shift Keying modulates the phase of the reference signal.",
            metadata={"source": "telecom.pdf", "page": 12},
        ),
        Document(
            page_content="OFDM divides high-rate data stream into multiple lower-rate subcarriers.",
            metadata={"source": "telecom.pdf", "page": 15},
        ),
    ]

    fallback = _build_extractive_fallback_answer(
        question="What is PSK?",
        retrieved_docs=docs,
        error_reason="rate limit",
    )

    assert "LLM Service Notice" in fallback
    assert "What is PSK?" in fallback
    assert "telecom.pdf" in fallback
    assert "Phase Shift Keying modulates" in fallback


def test_extractive_fallback_empty_docs():
    fallback = _build_extractive_fallback_answer(
        question="What is PSK?",
        retrieved_docs=[],
    )
    assert "LLM Service Notice" in fallback
    assert "no matching context was found" in fallback


def test_call_llm_with_fallback_returns_safe_default(monkeypatch):
    import pipeline.llm as pl

    # Force both primary and fallback to None to simulate total unavailability
    monkeypatch.setattr(pl, "get_llm", lambda: None)
    monkeypatch.setattr(pl, "get_fallback_llm", lambda: None)

    # Should safely return default_on_failure without throwing
    res = pl.call_llm_with_fallback(
        chain=None,
        inputs={"question": "q"},
        default_on_failure="safe_verdict",
    )
    assert res == "safe_verdict"
