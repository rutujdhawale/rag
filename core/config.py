"""
core/config.py

Centralized, validated configuration for Hybrid RAG.

Settings come from environment variables (and a local `.env`), are validated
once, and are passed explicitly to services.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Optional

from dotenv import load_dotenv

load_dotenv(Path.cwd() / ".env")

ROLES = ("generation", "rewrite", "decomposition", "grading", "summarization")


class ConfigError(ValueError):
    """Raised when configuration values are invalid."""


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "1" if default else "0").lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Validated runtime settings. Construct with `Settings.from_env()`."""

    data_dir: Path = Path("./data")
    storage_dir: Path = Path("./storage")
    index_dir: Path = Path("./faiss_index/v2")
    log_dir: Path = Path("./logs")

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 32
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    fusion: Literal["rrf", "weighted"] = "rrf"
    semantic_weight: float = 0.6
    keyword_weight: float = 0.4
    top_k: int = 5
    fetch_k: int = 20
    rrf_k: int = 60
    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    dedup_threshold: float = 0.85
    max_chunks_per_source: int = 3
    context_token_budget: int = 3000
    rerank_pool: int = 10
    rerank_weight: float = 0.5
    # Cross-encoder logit thresholds (ms-marco MiniLM: relevant > 0, unrelated < -8)
    weak_evidence_score: float = -2.0
    no_answer_score: float = -9.0
    context_min_score: float = -6.0

    # LLM
    llm_provider: str = "groq"
    provider_order: tuple = ("groq", "openrouter", "cerebras", "gemini")
    allow_fallback: bool = True
    role_models: Dict[str, str] = field(default_factory=dict)
    temperature: float = 0.2
    reasoning_effort: str = "low"  # gpt-oss / reasoning models: low | medium | high
    request_timeout: float = 60.0
    max_retries: int = 3

    # Memory
    short_term_token_budget: int = 1200
    summarize_after_messages: int = 12
    history_retrieval_k: int = 3

    # Web search tool (Tavily). Offered only when TAVILY_API_KEY is set; /web on|off toggles it.
    web_search: bool = True
    web_max_results: int = 5
    web_search_depth: str = "basic"  # basic (1 credit) | advanced (2 credits)
    web_max_calls: int = 2           # searches allowed per answer (fallback + tool calls)
    web_fallback_score: float = -4.0  # search the web when the best document passage scores below this
    web_min_relevance: float = -4.0  # cross-encoder score a web result needs to reach the model
    web_blocklist: tuple = ("pinterest.com", "quora.com", "facebook.com", "instagram.com",
                            "tiktok.com", "x.com", "twitter.com")

    theme: Literal["dark", "teal", "light"] = "dark"

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "hybrid_rag.db"

    @classmethod
    def from_env(cls) -> "Settings":
        provider = _env("LLM_PROVIDER", "groq").lower()
        order_raw = _env("LLM_PROVIDER_ORDER", "")
        order = tuple(p.strip().lower() for p in order_raw.split(",") if p.strip()) or (
            provider,
            *[p for p in ("groq", "openrouter", "cerebras", "gemini") if p != provider],
        )
        role_models = {}
        for role in ROLES:
            value = os.getenv(f"MODEL_{role.upper()}")
            if value and value.strip():
                role_models[role] = value.strip()
        s = cls(
            data_dir=Path(_env("DATA_DIR", "./data")),
            storage_dir=Path(_env("STORAGE_DIR", "./storage")),
            index_dir=Path(_env("INDEX_DIR", "./faiss_index/v2")),
            log_dir=Path(_env("LOG_DIR", "./logs")),
            embedding_model=_env("EMBEDDING_MODEL", cls.embedding_model),
            embedding_device=_env("EMBEDDING_DEVICE", "auto"),
            embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 32),
            chunk_size=_env_int("CHUNK_SIZE", 1000),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
            fusion=_env("FUSION_METHOD", "rrf").lower(),  # type: ignore[arg-type]
            semantic_weight=_env_float("SEMANTIC_WEIGHT", 0.6),
            keyword_weight=_env_float("KEYWORD_WEIGHT", 0.4),
            top_k=_env_int("RETRIEVER_TOP_K", 5),
            fetch_k=_env_int("RETRIEVER_FETCH_K", 20),
            rrf_k=_env_int("RRF_K", 60),
            rerank=_env_bool("ENABLE_RERANKER", True),
            reranker_model=_env("RERANKER_MODEL", cls.reranker_model),
            dedup_threshold=_env_float("DEDUP_THRESHOLD", 0.85),
            max_chunks_per_source=_env_int("MAX_CHUNKS_PER_SOURCE", 3),
            context_token_budget=_env_int("CONTEXT_TOKEN_BUDGET", 3000),
            rerank_pool=_env_int("RERANK_POOL", 10),
            rerank_weight=_env_float("RERANK_WEIGHT", 0.5),
            weak_evidence_score=_env_float("WEAK_EVIDENCE_SCORE", -2.0),
            no_answer_score=_env_float("NO_ANSWER_SCORE", -9.0),
            context_min_score=_env_float("CONTEXT_MIN_SCORE", -6.0),
            llm_provider=provider,
            provider_order=order,
            allow_fallback=_env_bool("LLM_ALLOW_FALLBACK", True),
            role_models=role_models,
            temperature=_env_float("LLM_TEMPERATURE", _env_float("GROQ_TEMPERATURE", 0.2)),
            reasoning_effort=_env("REASONING_EFFORT", "low").lower(),
            request_timeout=_env_float("LLM_TIMEOUT", 60.0),
            max_retries=_env_int("LLM_MAX_RETRIES", 3),
            short_term_token_budget=_env_int("SHORT_TERM_TOKEN_BUDGET", 1200),
            summarize_after_messages=_env_int("SUMMARIZE_AFTER_MESSAGES", 12),
            history_retrieval_k=_env_int("HISTORY_RETRIEVAL_K", 3),
            web_search=_env_bool("WEB_SEARCH", True),
            web_max_results=_env_int("WEB_SEARCH_MAX_RESULTS", 5),
            web_search_depth=_env("WEB_SEARCH_DEPTH", "basic").lower(),
            web_max_calls=_env_int("WEB_SEARCH_MAX_CALLS", 2),
            web_fallback_score=_env_float("WEB_FALLBACK_SCORE", -4.0),
            web_min_relevance=_env_float("WEB_MIN_RELEVANCE", -4.0),
            web_blocklist=tuple(d.strip().lower() for d in _env(
                "WEB_SEARCH_BLOCKLIST", "pinterest.com,quora.com,facebook.com,instagram.com,tiktok.com,"
                "x.com,twitter.com").split(",") if d.strip()),
            theme=_env("TUI_THEME", "dark").lower(),  # type: ignore[arg-type]
        )
        s.validate()
        return s

    def validate(self) -> None:
        errors = []
        if self.fusion not in ("rrf", "weighted"):
            errors.append(f"FUSION_METHOD must be 'rrf' or 'weighted', got {self.fusion!r}")
        if not (0 <= self.semantic_weight <= 1 and 0 <= self.keyword_weight <= 1):
            errors.append("SEMANTIC_WEIGHT and KEYWORD_WEIGHT must be between 0 and 1")
        if not 0 <= self.rerank_weight <= 1:
            errors.append(f"RERANK_WEIGHT must be between 0 and 1, got {self.rerank_weight}")
        if self.semantic_weight + self.keyword_weight <= 0:
            errors.append("SEMANTIC_WEIGHT + KEYWORD_WEIGHT must be > 0")
        if not 1 <= self.top_k <= 50:
            errors.append("RETRIEVER_TOP_K must be between 1 and 50")
        if self.fetch_k < self.top_k:
            errors.append("RETRIEVER_FETCH_K must be >= RETRIEVER_TOP_K")
        if self.chunk_overlap >= self.chunk_size:
            errors.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if not 0 < self.dedup_threshold <= 1:
            errors.append("DEDUP_THRESHOLD must be in (0, 1]")
        if self.context_token_budget < 200:
            errors.append("CONTEXT_TOKEN_BUDGET must be >= 200")
        if self.theme not in ("dark", "teal", "light"):
            errors.append("TUI_THEME must be 'dark', 'teal' or 'light'")
        if not 0 <= self.temperature <= 2:
            errors.append("LLM_TEMPERATURE must be between 0 and 2")
        if not 1 <= self.web_max_results <= 10:
            errors.append("WEB_SEARCH_MAX_RESULTS must be between 1 and 10")
        if self.web_search_depth not in ("basic", "advanced"):
            errors.append("WEB_SEARCH_DEPTH must be 'basic' or 'advanced'")
        if not 1 <= self.web_max_calls <= 5:
            errors.append("WEB_SEARCH_MAX_CALLS must be between 1 and 5")
        if errors:
            raise ConfigError("; ".join(errors))


_settings: Optional[Settings] = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings.from_env()
    return _settings
