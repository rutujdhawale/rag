"""
core/providers.py

Provider abstraction for free/cheap OpenAI-compatible LLM APIs.

* One client per provider (Groq, OpenRouter, Cerebras, Gemini), all through
  the official `openai` SDK pointed at each provider's OpenAI-compatible URL.
* Models are configurable per role (generation, rewrite, decomposition,
  grading, summarization).
* Retries with exponential backoff + jitter on rate limits, timeouts and 5xx,
  honouring `Retry-After`. Auth / bad-request / not-found errors are not
  retried on the same provider.
* Fallback to the next configured provider is explicit: the result always
  says which provider and model produced the text, whether a fallback was
  used and why. A stream that fails half way emits a `reset` event before the
  fallback provider starts, so partial text is never silently merged.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from core.textutil import count_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    key_env: str
    model_env: str
    default_model: Optional[str]
    docs: str


PROVIDERS: Dict[str, ProviderSpec] = {
    "groq": ProviderSpec("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL",
                         "openai/gpt-oss-20b", "https://console.groq.com/docs/rate-limits"),
    "openrouter": ProviderSpec("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                               "OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free",
                               "https://openrouter.ai/docs/api-reference/limits"),
    "cerebras": ProviderSpec("cerebras", "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY",
                             "CEREBRAS_MODEL", "gpt-oss-120b",
                             "https://inference-docs.cerebras.ai/support/rate-limits"),
    # Gemini model ids change often; set GEMINI_MODEL explicitly.
    "gemini": ProviderSpec("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
                           "GEMINI_API_KEY", "GEMINI_MODEL", None,
                           "https://ai.google.dev/gemini-api/docs/openai"),
}

ROLE_MAX_TOKENS = {"generation": 1200, "rewrite": 120, "decomposition": 200, "grading": 10,
                   "summarization": 400}


class LLMError(RuntimeError):
    def __init__(self, message: str, attempts: Optional[list] = None):
        super().__init__(message)
        self.attempts = attempts or []


class LLMCancelled(RuntimeError):
    pass


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    error: str = ""
    retries: int = 0
    latency_ms: float = 0.0


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    role: str
    fallback_used: bool = False
    fallback_reason: str = ""
    latency_ms: float = 0.0
    ttft_ms: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    attempts: List[Attempt] = field(default_factory=list)
    # Function calls the model asked for: [{"id", "name", "arguments"}] (arguments is a JSON string)
    tool_calls: List[dict] = field(default_factory=list)


class _NonRetryable(Exception):
    pass


def _classify(exc: Exception) -> tuple[bool, Optional[float], str]:
    """Return (retryable, retry_after_seconds, short_reason)."""
    try:
        import openai
    except ImportError:  # pragma: no cover
        openai = None
    status = getattr(exc, "status_code", None)
    retry_after = None
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            ra = resp.headers.get("retry-after")
            retry_after = float(ra) if ra else None
        except (TypeError, ValueError, AttributeError):
            retry_after = None
    name = type(exc).__name__
    if openai is not None:
        if isinstance(exc, openai.RateLimitError):
            return True, retry_after, "rate limited (429)"
        if isinstance(exc, (openai.APITimeoutError,)):
            return True, None, "timeout"
        if isinstance(exc, openai.APIConnectionError):
            return True, None, "connection error"
        if isinstance(exc, openai.AuthenticationError):
            return False, None, "authentication failed (check API key)"
        if isinstance(exc, openai.PermissionDeniedError):
            return False, None, "permission denied"
        if isinstance(exc, openai.NotFoundError):
            return False, None, "model not found"
        if isinstance(exc, openai.BadRequestError):
            return False, None, f"bad request: {str(exc)[:160]}"
    if status is not None and status >= 500:
        return True, retry_after, f"server error ({status})"
    if isinstance(exc, TimeoutError):
        return True, None, "timeout"
    return False, None, f"{name}: {str(exc)[:160]}"


class LLMClient:
    """Role-aware client with retries and explicit, reported fallback."""

    def __init__(self, order: List[str], role_models: Optional[Dict[str, str]] = None,
                 temperature: float = 0.2, timeout: float = 60.0, max_retries: int = 3,
                 reasoning_effort: str = "low",
                 allow_fallback: bool = True, base_delay: float = 1.0, max_delay: float = 20.0,
                 env: Optional[Dict[str, str]] = None, client_factory: Optional[Callable] = None):
        self.order = [p for p in order if p in PROVIDERS]
        self.role_models = role_models or {}
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort if reasoning_effort in ("low", "medium", "high") else "low"
        self.timeout = timeout
        self.max_retries = max_retries
        self.allow_fallback = allow_fallback
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.env = env if env is not None else os.environ
        self._client_factory = client_factory
        self._clients: Dict[str, object] = {}
        self._lock = threading.Lock()
        self.sleep = time.sleep
        self.preferred: Optional[str] = None  # user-selected via /model

    # -- configuration -------------------------------------------------------------
    def configured(self) -> List[str]:
        """Providers that have an API key and a model."""
        return [p for p in self.order if self.env.get(PROVIDERS[p].key_env) and self.model_for(p, "generation")]

    def model_for(self, provider: str, role: str) -> Optional[str]:
        override = self.role_models.get(role)
        if override:
            if ":" in override and override.split(":", 1)[0] in PROVIDERS:
                prov, model = override.split(":", 1)
                if prov == provider:
                    return model
            elif provider == self.primary():
                return override
        spec = PROVIDERS[provider]
        return self.env.get(spec.model_env) or spec.default_model

    def primary(self) -> Optional[str]:
        if self.preferred and self.preferred in self.order:
            return self.preferred
        return self.order[0] if self.order else None

    def chain(self, role: str) -> List[str]:
        override = self.role_models.get(role, "")
        first = override.split(":", 1)[0] if ":" in override and override.split(":", 1)[0] in PROVIDERS \
            else self.primary()
        rest = [p for p in self.order if p != first]
        chain = [first] + rest if first else rest
        chain = [p for p in chain if p in self.configured()]
        return chain if self.allow_fallback else chain[:1]

    def describe(self) -> List[dict]:
        out = []
        for p in self.order:
            spec = PROVIDERS[p]
            out.append({
                "provider": p,
                "configured": bool(self.env.get(spec.key_env)),
                "models": {r: self.model_for(p, r) for r in ROLE_MAX_TOKENS},
                "base_url": spec.base_url,
                "primary": p == self.primary(),
            })
        return out

    def _client(self, provider: str):
        with self._lock:
            if provider not in self._clients:
                spec = PROVIDERS[provider]
                if self._client_factory is not None:
                    self._clients[provider] = self._client_factory(provider)
                else:
                    from openai import OpenAI

                    self._clients[provider] = OpenAI(
                        api_key=self.env.get(spec.key_env), base_url=spec.base_url,
                        timeout=self.timeout, max_retries=0,
                    )
            return self._clients[provider]

    def prewarm(self, timeout: float = 5.0) -> bool:
        """Build the primary provider's client and open its HTTPS connection ahead of the first
        question (one cheap model-list request). Saves about a second on the first answer."""
        provider = self.primary()
        if not provider:
            return False
        try:
            client = self._client(provider)
            if self._client_factory is None:
                client.with_options(timeout=timeout).models.list()
            return True
        except Exception as exc:  # offline or bad key: the real call will report it properly
            logger.debug("prewarm failed: %s", exc)
            return False

    # -- calls --------------------------------------------------------------------------
    def complete(self, role: str, messages: List[dict], stream: bool = False,
                 on_event: Optional[Callable[[dict], None]] = None,
                 cancel: Optional[threading.Event] = None, max_tokens: Optional[int] = None,
                 temperature: Optional[float] = None, tools: Optional[List[dict]] = None,
                 tool_choice=None) -> LLMResult:
        """Run one completion down the fallback chain. With `tools`, the result may carry
        `tool_calls` instead of (or as well as) text; the caller runs them and calls again."""
        chain = self.chain(role)
        if not chain:
            raise LLMError("No LLM provider is configured. Add GROQ_API_KEY (or another provider key) to .env.")
        emit = on_event or (lambda e: None)
        attempts: List[Attempt] = []
        first_reason = ""
        for pos, provider in enumerate(chain):
            model = self.model_for(provider, role)
            if pos > 0:
                emit({"type": "fallback", "from": chain[pos - 1], "to": provider, "reason": first_reason})
            try:
                res = self._call_with_retries(provider, model, role, messages, stream, emit, cancel,
                                              max_tokens or ROLE_MAX_TOKENS.get(role, 800),
                                              self.temperature if temperature is None else temperature,
                                              attempts, tools, tool_choice)
            except LLMCancelled:
                raise
            except _NonRetryable as exc:
                first_reason = first_reason or f"{provider}: {exc}"
                continue
            res.attempts = attempts
            if pos > 0:
                res.fallback_used = True
                res.fallback_reason = first_reason
            logger.info("llm call", extra={"data": {
                "role": role, "provider": res.provider, "model": res.model,
                "fallback": res.fallback_used, "latency_ms": round(res.latency_ms),
                "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens}})
            return res
        summary = "; ".join(f"{a.provider}/{a.model}: {a.error}" for a in attempts if not a.ok)
        raise LLMError(f"All providers failed for {role}. {summary}", attempts)

    def _call_with_retries(self, provider, model, role, messages, stream, emit, cancel,
                           max_tokens, temperature, attempts, tools=None, tool_choice=None) -> LLMResult:
        att = Attempt(provider, model, ok=False)
        attempts.append(att)
        t0 = time.perf_counter()
        for retry in range(self.max_retries + 1):
            if cancel is not None and cancel.is_set():
                raise LLMCancelled()
            emitted = {"n": 0}
            try:
                res = self._call_once(provider, model, role, messages, stream, emit, cancel,
                                      max_tokens, temperature, emitted, tools, tool_choice)
                att.ok, att.retries = True, retry
                att.latency_ms = res.latency_ms
                return res
            except LLMCancelled:
                raise
            except Exception as exc:
                retryable, retry_after, reason = _classify(exc)
                att.error, att.retries = reason, retry
                att.latency_ms = (time.perf_counter() - t0) * 1000
                if emitted["n"]:
                    emit({"type": "reset", "reason": f"{provider} stream interrupted: {reason}"})
                logger.warning("llm attempt failed", extra={"data": {
                    "provider": provider, "model": model, "role": role, "retry": retry, "reason": reason}})
                if not retryable or retry >= self.max_retries:
                    raise _NonRetryable(reason) from exc
                delay = retry_after if retry_after is not None else \
                    self.base_delay * (2 ** retry) + random.uniform(0, 0.5)
                delay = min(delay, self.max_delay)
                emit({"type": "retry", "provider": provider, "attempt": retry + 1,
                      "delay": round(delay, 1), "reason": reason})
                waited = 0.0
                while waited < delay:
                    if cancel is not None and cancel.is_set():
                        raise LLMCancelled()
                    step = min(0.25, delay - waited)
                    self.sleep(step)
                    waited += step
        raise _NonRetryable("retries exhausted")  # pragma: no cover

    def _call_once(self, provider, model, role, messages, stream, emit, cancel, max_tokens,
                   temperature, emitted, tools=None, tool_choice=None) -> LLMResult:
        client = self._client(provider)
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        if "gpt-oss" in model:
            # gpt-oss spends output tokens on hidden reasoning before the answer. Helper roles always
            # reason at "low"; answers use REASONING_EFFORT (default "low": several seconds faster,
            # no measurable accuracy loss on the eval set, see EVALUATION.md).
            effort = "low" if role != "generation" else self.reasoning_effort
            kwargs["reasoning_effort"] = effort
            kwargs["max_tokens"] = max_tokens + {"low": 400, "medium": 1500, "high": 3000}[effort]
        t0 = time.perf_counter()
        ttft = None
        usage = None
        calls: Dict[int, dict] = {}
        if not stream:
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            text = (msg.content or "").strip()
            for i, tc in enumerate(getattr(msg, "tool_calls", None) or []):
                calls[i] = {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments or ""}
            usage = getattr(resp, "usage", None)
        else:
            parts: List[str] = []
            resp = client.chat.completions.create(stream=True, **kwargs)
            for chunk in resp:
                if cancel is not None and cancel.is_set():
                    try:
                        resp.close()
                    except Exception:
                        pass
                    raise LLMCancelled()
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                d = chunk.choices[0].delta
                for tc in getattr(d, "tool_calls", None) or []:
                    # Streamed tool calls arrive in pieces keyed by index: the id and name come
                    # first, the JSON arguments are concatenated across chunks.
                    slot = calls.setdefault(getattr(tc, "index", 0) or 0, {"id": "", "name": "", "arguments": ""})
                    if getattr(tc, "id", None):
                        slot["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            slot["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            slot["arguments"] += fn.arguments
                delta = getattr(d, "content", None)
                if delta:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    parts.append(delta)
                    emitted["n"] += 1
                    emit({"type": "token", "text": delta})
            text = "".join(parts).strip()
        latency = (time.perf_counter() - t0) * 1000
        tool_calls = [c for _, c in sorted(calls.items()) if c["name"]]
        for n, c in enumerate(tool_calls):
            c["id"] = c["id"] or f"call_{n}"
        if not text and not tool_calls:
            raise RuntimeError("empty response")
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        estimated = False
        if not prompt_tokens:
            prompt_tokens = sum(count_tokens(m.get("content") or "") for m in messages)
            completion_tokens = count_tokens(text)
            estimated = True
        return LLMResult(text=text, provider=provider, model=model, role=role, latency_ms=latency,
                         ttft_ms=ttft, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                         tokens_estimated=estimated, tool_calls=tool_calls)


def from_settings(settings) -> LLMClient:
    return LLMClient(order=list(settings.provider_order), role_models=settings.role_models,
                     temperature=settings.temperature, timeout=settings.request_timeout,
                     reasoning_effort=getattr(settings, "reasoning_effort", "low"),
                     max_retries=settings.max_retries, allow_fallback=settings.allow_fallback)
