"""Provider abstraction: retries, backoff, explicit fallback, streaming resets, cancel."""

import threading

import openai
import pytest

from core.providers import LLMCancelled, LLMClient, LLMError
from tests.fakes import ScriptedClient, http_error

ENV = {"GROQ_API_KEY": "x", "OPENROUTER_API_KEY": "y"}
MSG = [{"role": "user", "content": "hi"}]


def make(scripts, env=ENV, **kw):
    clients = {p: ScriptedClient(s) for p, s in scripts.items()}
    c = LLMClient(["groq", "openrouter"], env=env, client_factory=lambda p: clients[p], base_delay=0.01, **kw)
    slept = []
    c.sleep = slept.append
    return c, clients, slept


def test_success_first_try():
    c, clients, _ = make({"groq": ["hello there"]})
    r = c.complete("generation", MSG)
    assert r.text == "hello there" and r.provider == "groq" and not r.fallback_used
    assert r.prompt_tokens == 7 and r.completion_tokens == 3 and not r.tokens_estimated


def test_rate_limit_retries_with_retry_after():
    c, clients, slept = make({"groq": [http_error(openai.RateLimitError, 429, {"retry-after": "2"}), "ok now"]})
    events = []
    r = c.complete("generation", MSG, on_event=events.append)
    assert r.text == "ok now" and r.provider == "groq"
    assert sum(slept) == pytest.approx(2.0)
    assert any(e["type"] == "retry" and e["delay"] == 2.0 for e in events)
    assert r.attempts[0].retries == 1


def test_auth_error_falls_back_and_reports_it():
    c, clients, _ = make({"groq": [http_error(openai.AuthenticationError, 401)], "openrouter": ["from OR"]})
    events = []
    r = c.complete("generation", MSG, on_event=events.append)
    assert r.provider == "openrouter" and r.fallback_used
    assert "authentication" in r.fallback_reason
    assert any(e["type"] == "fallback" and e["to"] == "openrouter" for e in events)
    assert len(clients["groq"].calls) == 1  # auth errors are not retried


def test_fallback_disabled_raises():
    c, _, _ = make({"groq": [http_error(openai.AuthenticationError, 401)], "openrouter": ["x"]},
                   allow_fallback=False)
    with pytest.raises(LLMError):
        c.complete("generation", MSG)


def test_stream_interrupted_emits_reset_then_falls_back():
    broken = ("stream", ["partial ", "answer"], http_error(openai.AuthenticationError, 401))
    c, _, _ = make({"groq": [broken], "openrouter": ["full answer"]})
    events = []
    r = c.complete("generation", MSG, stream=True, on_event=events.append)
    types = [e["type"] for e in events]
    assert types.index("reset") < types.index("fallback")
    assert r.text == "full answer" and r.fallback_used
    assert r.ttft_ms is not None


def test_all_fail_lists_attempts():
    err = lambda: http_error(openai.InternalServerError, 503)  # noqa: E731
    c, _, slept = make({"groq": [err() for _ in range(5)], "openrouter": [err() for _ in range(5)]}, max_retries=1)
    with pytest.raises(LLMError) as ei:
        c.complete("generation", MSG)
    assert "groq" in str(ei.value) and "openrouter" in str(ei.value)
    assert len(ei.value.attempts) == 2


def test_cancel_before_call():
    c, clients, _ = make({"groq": ["x"]})
    ev = threading.Event()
    ev.set()
    with pytest.raises(LLMCancelled):
        c.complete("generation", MSG, cancel=ev)
    assert clients["groq"].calls == []


def test_no_provider_configured():
    c, _, _ = make({}, env={})
    with pytest.raises(LLMError, match="No LLM provider"):
        c.complete("generation", MSG)


def test_role_model_override_and_gpt_oss_reasoning():
    c, clients, _ = make({"groq": ["ok"], "openrouter": ["ok"]})
    c.role_models = {"rewrite": "openrouter:some/model:free"}
    assert c.chain("rewrite")[0] == "openrouter"
    c.complete("rewrite", MSG)
    assert clients["openrouter"].calls[0]["model"] == "some/model:free"
    c.complete("generation", MSG)
    call = clients["groq"].calls[0]
    assert call["model"] == "openai/gpt-oss-20b" and call["reasoning_effort"] == "low"
    c.reasoning_effort = "medium"
    c.complete("generation", MSG)
    assert clients["groq"].calls[1]["reasoning_effort"] == "medium"


def test_missing_usage_is_estimated():
    c, _, _ = make({"groq": [("stream", ["some ", "words"], None)]})
    r = c.complete("generation", MSG, stream=True)
    assert r.tokens_estimated and r.completion_tokens > 0


def test_preferred_provider_switch():
    c, clients, _ = make({"groq": ["g"], "openrouter": ["o"]})
    c.preferred = "openrouter"
    assert c.complete("generation", MSG).provider == "openrouter"
    assert not clients["groq"].calls


def test_describe_never_contains_keys():
    c, _, _ = make({}, env={"GROQ_API_KEY": "sk-secret-value"})
    assert "sk-secret-value" not in repr(c.describe())
