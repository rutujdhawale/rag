"""
pipeline/llm.py

Dual-provider LLM setup for the Hybrid RAG pipeline with graceful failure handling:
  - Primary:  OpenRouter (e.g. meta-llama/llama-3.3-70b-instruct:free) or Groq
  - Fallback: Groq (llama-3.3-70b-versatile) or OpenRouter
  - Resilient Failover: Exponential backoff with jitter on transient errors (429, 503, timeouts)
  - Extractive Offline Degradation: Returns structured context synthesis if all remote APIs fail

Usage:
    from pipeline.llm import get_llm, generate_answer, stream_answer, check_llm_endpoints

    llm = get_llm()
    answer = generate_answer("your question", retrieved_docs, llm=llm)
"""

import os
import sys
import time
import random
import logging
from pathlib import Path
from typing import List, Optional, Union, Dict, Any, Generator

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip("\"'")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip("\"'")

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", os.getenv("GROQ_TEMPERATURE", 0.2)))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

# Transient HTTP errors eligible for exponential backoff retry
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# RAG Prompt Template
# ---------------------------------------------------------------------------
RAG_PROMPT_TEMPLATE = """You are an expert AI assistant. Answer the user's question directly, clearly, and accurately based on the provided context.

Guidelines:
- Deliver a clear, concise, well-structured answer in clean Markdown (use concise bullet points or short paragraphs).
- Focus directly on facts, key insights, and actionable answers requested by the user.
- Synthesize information cleanly without repeating raw context phrases.
- If the context does not contain enough info, state what is known directly in 1-2 sentences.

Context:
{context}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Resilient Retry Helper
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn,
    max_retries: int = 2,
    base_delay: float = 1.0,
    backoff_factor: float = 2.0,
    provider_name: str = "LLM",
):
    """
    Executes a callable with exponential backoff and jitter for transient errors.
    """
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_exception = e
            err_str = str(e).lower()
            is_transient = (
                "429" in err_str
                or "rate" in err_str
                or "timeout" in err_str
                or "timed out" in err_str
                or "503" in err_str
                or "502" in err_str
                or "overloaded" in err_str
                or "connection error" in err_str
            )
            if attempt < max_retries and is_transient:
                sleep_time = (base_delay * (backoff_factor ** attempt)) + random.uniform(0.1, 0.5)
                logger.warning(
                    f"[{provider_name}] Transient error ({e}). Retrying in {sleep_time:.2f}s "
                    f"(attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(sleep_time)
            else:
                break
    raise last_exception


# ---------------------------------------------------------------------------
# Provider Builders
# ---------------------------------------------------------------------------
def get_openrouter_llm(
    model: str = OPENROUTER_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> BaseChatModel:
    """Build a ChatOpenAI instance pointing at OpenRouter's API."""
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set.")
    if ChatOpenAI is None:
        raise ImportError("langchain-openai is not installed.")

    logger.debug(f"Initializing OpenRouter LLM (model='{model}')...")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=2048,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "Hybrid RAG Pipeline",
        },
        request_timeout=30.0,
    )


def get_groq_llm(
    model: str = GROQ_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> BaseChatModel:
    """Build a ChatGroq fallback LLM instance."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set.")
    if ChatGroq is None:
        raise ImportError("langchain-groq is not installed.")

    logger.debug(f"Initializing Groq LLM (model='{model}')...")
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=GROQ_API_KEY,
        timeout=30.0,
    )


# ---------------------------------------------------------------------------
# Provider Routing & Fallback Management
# ---------------------------------------------------------------------------
_primary_llm: Optional[BaseChatModel] = None
_fallback_llm: Optional[BaseChatModel] = None


def get_llm() -> BaseChatModel:
    """
    Return the primary configured LLM with automatic graceful fallback.
    """
    global _primary_llm
    if _primary_llm is not None:
        return _primary_llm

    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        try:
            _primary_llm = get_groq_llm()
            return _primary_llm
        except Exception as e:
            logger.warning(f"Groq unavailable ({e}); attempting OpenRouter as primary...")
            try:
                _primary_llm = get_openrouter_llm()
                return _primary_llm
            except Exception as e2:
                logger.error(f"Both Groq and OpenRouter failed to initialize: {e2}")
    else:
        try:
            _primary_llm = get_openrouter_llm()
            return _primary_llm
        except Exception as e:
            logger.warning(f"OpenRouter unavailable ({e}); attempting Groq as primary...")
            try:
                _primary_llm = get_groq_llm()
                return _primary_llm
            except Exception as e2:
                logger.error(f"Both OpenRouter and Groq failed to initialize: {e2}")

    # If both fail at init time, return a lazy stub that degrades gracefully
    return None


def get_fallback_llm() -> Optional[BaseChatModel]:
    """Return the secondary/fallback LLM provider."""
    global _fallback_llm
    if _fallback_llm is not None:
        return _fallback_llm

    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    # If primary is groq, fallback is openrouter; vice-versa
    if provider == "groq":
        try:
            _fallback_llm = get_openrouter_llm()
        except Exception as e:
            logger.debug(f"OpenRouter fallback not available: {e}")
            _fallback_llm = None
    else:
        try:
            _fallback_llm = get_groq_llm()
        except Exception as e:
            logger.debug(f"Groq fallback not available: {e}")
            _fallback_llm = None

    return _fallback_llm


# ---------------------------------------------------------------------------
# Context Formatting & Extractive Fallback
# ---------------------------------------------------------------------------
def _format_context(documents: List[Document]) -> str:
    """Format retrieved Documents into context string with source provenance."""
    if not documents:
        return "(no relevant context found)"

    formatted_chunks = []
    for i, doc in enumerate(documents, start=1):
        source = Path(doc.metadata.get("source", "unknown")).name
        file_type = doc.metadata.get("file_type", "text")
        page = doc.metadata.get("page")
        page_str = f" | Page: {page}" if page is not None else ""
        label = f"[Chunk {i} | Source: {source}{page_str} | Type: {file_type}]"
        formatted_chunks.append(f"{label}\n{doc.page_content}")

    return "\n\n".join(formatted_chunks)


def _build_extractive_fallback_answer(
    question: str,
    retrieved_docs: List[Document],
    error_reason: str = "LLM provider temporarily unavailable",
) -> str:
    """
    Extractive fallback when all remote LLMs fail:
    Synthesizes the best retrieved document excerpts directly so the user still
    receives grounded facts rather than a blank failure.
    """
    if not retrieved_docs:
        return (
            "⚠️ **LLM Service Notice**: Unable to reach remote LLM providers "
            f"({error_reason}), and no matching context was found in the local knowledge base."
        )

    lines = [
        "⚠️ **LLM Service Notice**: External LLM inference is currently unreachable "
        f"({error_reason}).",
        "",
        f"### 📄 Ground-Truth Excerpts Retrieved for: *\"{question}\"*",
        "",
    ]
    for i, doc in enumerate(retrieved_docs[:4], start=1):
        src = Path(doc.metadata.get("source", "Document")).name
        page = doc.metadata.get("page")
        page_str = f", p. {page}" if page is not None else ""
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 280:
            snippet = snippet[:280] + "..."
        lines.append(f"**[{i}] {src}{page_str}**")
        lines.append(f"> {snippet}\n")

    lines.append("*(Showing direct hybrid retrieval excerpts while remote LLMs are offline.)*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core Invocations with Fallback Protection
# ---------------------------------------------------------------------------
def call_llm_with_fallback(
    chain,
    inputs: dict,
    primary_llm: Optional[BaseChatModel] = None,
    default_on_failure: str = "yes",
) -> str:
    """
    Call a LangChain chain with automatic primary-to-fallback failover and retries.
    Never crashes the application: returns default_on_failure if all providers fail.
    """
    primary = primary_llm or get_llm()
    fallback = get_fallback_llm()

    def _invoke(model):
        if hasattr(chain, "first"):
            prompt_part = chain.first
            runnable = prompt_part | model
        elif hasattr(chain, "invoke"):
            runnable = chain | model
        else:
            runnable = chain
        return runnable.invoke(inputs).content

    # 1. Attempt Primary with backoff
    if primary is not None:
        try:
            return retry_with_backoff(
                lambda: _invoke(primary),
                max_retries=1,
                provider_name="Primary LLM",
            )
        except Exception as e:
            logger.warning(f"Primary LLM call failed ({e}). Switching to fallback...")

    # 2. Attempt Fallback with backoff
    if fallback is not None:
        try:
            return retry_with_backoff(
                lambda: _invoke(fallback),
                max_retries=1,
                provider_name="Fallback LLM",
            )
        except Exception as e2:
            logger.error(f"Fallback LLM also failed: {e2}")

    # 3. Graceful degradation: return safe default
    logger.warning(f"All LLM providers unavailable — returning safe default: '{default_on_failure}'")
    return default_on_failure


def generate_answer(
    question: str,
    retrieved_docs: List[Document],
    llm: Optional[BaseChatModel] = None,
) -> str:
    """
    Generate an answer using retrieved chunks as context.
    If both primary and fallback LLMs fail, degrades gracefully to an extractive summary.
    """
    model = llm or get_llm()
    fallback = get_fallback_llm()
    context = _format_context(retrieved_docs)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    def _run_model(target_model):
        chain = prompt | target_model
        res = chain.invoke({"context": context, "question": question})
        return res.content

    # 1. Try Primary LLM
    if model is not None:
        try:
            return retry_with_backoff(
                lambda: _run_model(model),
                max_retries=1,
                provider_name="Primary Generation",
            )
        except Exception as e:
            logger.warning(f"Primary LLM generation failed: {e}. Trying fallback...")

    # 2. Try Fallback LLM
    if fallback is not None:
        try:
            return retry_with_backoff(
                lambda: _run_model(fallback),
                max_retries=1,
                provider_name="Fallback Generation",
            )
        except Exception as e2:
            logger.error(f"Fallback LLM generation also failed: {e2}")

    # 3. Graceful Extractive Fallback
    return _build_extractive_fallback_answer(
        question=question,
        retrieved_docs=retrieved_docs,
        error_reason="rate-limit, timeout, or invalid API key",
    )


def stream_answer(
    question: str,
    retrieved_docs: List[Document],
    llm: Optional[BaseChatModel] = None,
) -> Generator[str, None, None]:
    """
    Stream tokens for a grounded answer. Falls back to secondary provider or extractive notice.
    """
    model = llm or get_llm()
    fallback = get_fallback_llm()
    context = _format_context(retrieved_docs)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # 1. Try primary stream
    if model is not None:
        try:
            chain = prompt | model
            for chunk in chain.stream({"context": context, "question": question}):
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield chunk.content
            return
        except Exception as e:
            logger.warning(f"Primary streaming failed ({e}). Switching to fallback...")

    # 2. Try fallback stream
    if fallback is not None:
        try:
            chain = prompt | fallback
            for chunk in chain.stream({"context": context, "question": question}):
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield chunk.content
            return
        except Exception as e2:
            logger.error(f"Fallback streaming also failed: {e2}")

    # 3. Yield graceful extractive summary
    yield _build_extractive_fallback_answer(
        question=question,
        retrieved_docs=retrieved_docs,
        error_reason="remote API unreachable",
    )


# ---------------------------------------------------------------------------
# Diagnostics & Endpoint Health Check
# ---------------------------------------------------------------------------
def check_llm_endpoints() -> List[Dict[str, Any]]:
    """
    Diagnostic probe testing reachability and latency of configured LLM providers.
    Used by TUI /check and CLI --check.
    """
    results = []

    # Probe Groq
    groq_info = {
        "provider": "Groq",
        "model": GROQ_MODEL,
        "configured": bool(GROQ_API_KEY),
        "status": "UNCONFIGURED",
        "latency_ms": 0.0,
        "error": None,
    }
    if GROQ_API_KEY:
        try:
            t0 = time.time()
            llm = get_groq_llm()
            res = llm.invoke("Reply with 'OK'")
            groq_info["latency_ms"] = round((time.time() - t0) * 1000, 1)
            groq_info["status"] = "HEALTHY"
        except Exception as e:
            groq_info["status"] = "ERROR"
            groq_info["error"] = str(e)[:100]
    results.append(groq_info)

    # Probe OpenRouter
    or_info = {
        "provider": "OpenRouter",
        "model": OPENROUTER_MODEL,
        "configured": bool(OPENROUTER_API_KEY),
        "status": "UNCONFIGURED",
        "latency_ms": 0.0,
        "error": None,
    }
    if OPENROUTER_API_KEY:
        try:
            t0 = time.time()
            llm = get_openrouter_llm()
            res = llm.invoke("Reply with 'OK'")
            or_info["latency_ms"] = round((time.time() - t0) * 1000, 1)
            or_info["status"] = "HEALTHY"
        except Exception as e:
            or_info["status"] = "ERROR"
            or_info["error"] = str(e)[:100]
    results.append(or_info)

    return results
