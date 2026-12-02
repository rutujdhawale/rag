"""
tests/fakes.py

Deterministic stand-ins for the embedding model, the cross-encoder and the
LLM providers, so core tests run offline and fast.
"""

from __future__ import annotations

import hashlib
import threading
from types import SimpleNamespace
from typing import List

import numpy as np

from core.textutil import keyword_overlap, tokenize

DIM = 64


def fake_embed(texts: List[str]) -> np.ndarray:
    """Hashed bag-of-words vectors: texts sharing words get high cosine."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for i, t in enumerate(texts):
        for tok in tokenize(t) or ["_empty"]:
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % DIM] += 1.0
    return out


class CountingEmbed:
    def __init__(self):
        self.calls = 0
        self.texts = 0

    def __call__(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return fake_embed(texts)


def fake_rerank(query: str, texts: List[str]) -> List[float]:
    """Keyword overlap mapped to a cross-encoder-like logit range (-10..10)."""
    return [keyword_overlap(query, t) * 20 - 10 for t in texts]


class FakeLLM:
    """Implements the LLMClient interface used by the engine."""

    def __init__(self, answers=None, fail=False, provider="fake", model="fake-model",
                 rewrite="standalone question about tcp", fail_roles=()):
        self.answers = list(answers or [])
        self.rewrite = rewrite
        self.fail_roles = set(fail_roles)
        self.fail = fail
        self.calls: List[dict] = []
        self.provider = provider
        self.model = model
        self.preferred = None
        self.order = [provider, "spare"]
        self.role_models = {}
        self.allow_fallback = True

    def chain(self, role):
        return [self.provider]

    def primary(self):
        return self.provider

    def model_for(self, provider, role):
        return self.model

    def configured(self):
        return [self.provider]

    def describe(self):
        return [{"provider": self.provider, "configured": True, "models": {"generation": self.model},
                 "base_url": "-", "primary": True}]

    def complete(self, role, messages, stream=False, on_event=None, cancel=None, **kw):
        from core.providers import LLMCancelled, LLMError, LLMResult

        self.calls.append({"role": role, "messages": messages})
        if cancel is not None and cancel.is_set():
            raise LLMCancelled()
        if self.fail or role in self.fail_roles:
            raise LLMError(f"All providers failed for {role}. fake: authentication failed")
        if role == "rewrite":
            text = self.rewrite
        elif role == "summarization":
            text = "Summary: user asked about networking."
        else:
            text = self.answers.pop(0) if self.answers else "TCP is reliable [1]."
        if stream and on_event:
            for w in text.split(" "):
                on_event({"type": "token", "text": w + " "})
        return LLMResult(text=text, provider=self.provider, model=self.model, role=role,
                         latency_ms=1.0, prompt_tokens=10, completion_tokens=5)


# ---------------------------------------------------------------------------
# Fake OpenAI-compatible client for provider tests
# ---------------------------------------------------------------------------
def _resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))


def _chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=None)


class ScriptedClient:
    """`script` is a list of actions: a str (reply), an Exception, or ('stream', [parts], exc_or_None)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        action = self.script.pop(0) if self.script else "ok"
        if isinstance(action, Exception):
            raise action
        if isinstance(action, tuple) and action[0] == "stream":
            parts, exc = action[1], action[2]

            def gen():
                for p in parts:
                    yield _chunk(p) if isinstance(p, str) else p  # non-str parts are prebuilt chunks
                if exc is not None:
                    raise exc
            return gen()
        if kwargs.get("stream"):
            return iter([_chunk(w + " ") for w in action.split(" ")])
        return _resp(action)


def http_error(cls, status, headers=None):
    import httpx

    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx.Response(status, headers=headers or {}, request=req)
    return cls(f"HTTP {status}", response=resp, body=None)


__all__ = ["fake_embed", "fake_rerank", "FakeLLM", "ScriptedClient", "http_error", "CountingEmbed",
           "threading"]
