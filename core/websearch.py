"""
core/websearch.py

Web search as a tool the answering model can call, backed by the Tavily API.

Web search is a conditional fallback. The engine searches only after hybrid
retrieval and relevance grading show the documents are too weak to answer, or
when the user asks with `/web <question>`. The answering model also gets a
`web_search(query)` tool for questions that need current information. Both
paths run the same checks before anything reaches the model: source
validation, deduplication and a cross-encoder relevance check (see
`check_results`). Survivors become extra numbered sources, cited and validated
exactly like document chunks; the source shown is the page URL.

All of it is used only when TAVILY_API_KEY is set and web search is switched
on (`/web on`, WEB_SEARCH in .env).

No SDK is needed: Tavily is one JSON POST, sent with httpx (already installed
with the `openai` package).
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from core.index import Chunk
from core.retrieval import ScoredChunk
from core.textutil import count_tokens, jaccard, keyword_overlap, shingles, truncate_to_tokens

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
TOOL_NAME = "web_search"

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Search the web for up-to-date information. Use it only when the numbered sources do not "
            "answer the question, when the user asks about recent or current events, or when the user "
            "explicitly asks you to search the web. Results are added as new numbered sources."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A short, specific web search query."},
            },
            "required": ["query"],
        },
    },
}


class WebSearchError(RuntimeError):
    pass


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    score: Optional[float] = None


@dataclass
class WebSearchRecord:
    """What one tool call did, kept on the answer for the footer, /sources and logs."""
    query: str
    results: int = 0
    ms: float = 0.0
    error: str = ""
    urls: List[str] = field(default_factory=list)
    received: int = 0                                      # results Tavily returned
    dropped: Dict[str, int] = field(default_factory=dict)  # reason -> count, from check_results


class TavilySearch:
    def __init__(self, api_key: Optional[str] = None, max_results: int = 5, depth: str = "basic",
                 timeout: float = 20.0, post: Optional[Callable] = None):
        self.api_key = api_key if api_key is not None else os.getenv("TAVILY_API_KEY", "").strip()
        self.max_results = max(1, min(int(max_results), 10))
        self.depth = depth if depth in ("basic", "advanced") else "basic"
        self.timeout = timeout
        self._post = post  # tests inject a fake; default is httpx.post

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, max_results: Optional[int] = None) -> List[WebResult]:
        if not self.configured:
            raise WebSearchError("TAVILY_API_KEY is not set")
        query = (query or "").strip()[:400]
        if not query:
            raise WebSearchError("empty search query")
        body = {"query": query, "max_results": max_results or self.max_results,
                "search_depth": self.depth, "include_answer": False, "include_raw_content": False}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        post = self._post
        if post is None:
            import httpx
            post = httpx.post
        try:
            resp = post(TAVILY_URL, json=body, headers=headers, timeout=self.timeout)
        except Exception as exc:
            raise WebSearchError(f"{type(exc).__name__}: {str(exc)[:120]}") from exc
        status = getattr(resp, "status_code", 200)
        if status == 401:
            raise WebSearchError("Tavily rejected the API key (401)")
        if status in (429, 432, 433):
            raise WebSearchError(f"Tavily rate limit or plan credits used up ({status})")
        if status >= 400:
            raise WebSearchError(f"Tavily error {status}")
        data = resp.json() or {}
        out = []
        for r in data.get("results", []) or []:
            url, content = (r.get("url") or "").strip(), (r.get("content") or "").strip()
            if url and content:
                out.append(WebResult(r.get("title") or url, url, content, r.get("score")))
        return out


def to_chunks(results: List[WebResult], max_tokens: int = 350) -> List[ScoredChunk]:
    """Web results as ScoredChunks, so citation parsing and the source list treat them like documents."""
    chunks = []
    for i, r in enumerate(results):
        text = truncate_to_tokens(f"{r.title}\n{r.content}", max_tokens)
        cid = "web:" + hashlib.sha1(r.url.encode("utf-8")).hexdigest()[:12]
        c = Chunk(id=cid, document_id="web", source=r.url, page=None, ordinal=i, text=text,
                  token_count=count_tokens(text), file_type="web")
        chunks.append(ScoredChunk(chunk=c, score=float(r.score or 0.0)))
    return chunks


# --------------------------------------------------------------------------- checking results
# Web pages are untrusted. Before any result reaches the model it goes through three gates:
#   1. source validation   http(s) URL with a real public host, not on the blocklist, enough text
#   2. deduplication       same page (normalised URL) or near-identical text, against the other
#                          results and against the passages already in the context
#   3. relevance check     the same cross-encoder that reranks document chunks scores each result
#                          against the question; results under WEB_MIN_RELEVANCE are dropped
# Survivors are sorted by relevance and capped at WEB_SEARCH_MAX_RESULTS.

TRACKING_PARAMS = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid")
DEFAULT_BLOCKLIST = ("pinterest.com", "quora.com", "facebook.com", "instagram.com", "tiktok.com",
                     "x.com", "twitter.com")


def normalize_url(url: str) -> str:
    """Canonical form used for duplicate detection: lower-case host without www, no fragment,
    no tracking parameters, no trailing slash."""
    from urllib.parse import parse_qsl, urlencode, urlsplit

    try:
        p = urlsplit(url.strip())
    except ValueError:
        return url.strip().lower()
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                             if not k.lower().startswith(TRACKING_PARAMS)))
    path = p.path.rstrip("/")
    return f"{host}{path}" + (f"?{query}" if query else "")


def validate_source(url: str, content: str, blocklist: Sequence[str] = DEFAULT_BLOCKLIST,
                    min_chars: int = 80) -> str:
    """Return "" when the result is usable, otherwise the reason it is rejected."""
    import ipaddress
    from urllib.parse import urlsplit

    try:
        p = urlsplit(url.strip())
        host = (p.hostname or "").lower().rstrip(".")
    except ValueError:
        return "invalid url"
    if p.scheme not in ("http", "https"):
        return "invalid url"
    if not host or "." not in host or host == "localhost" or host.endswith((".local", ".internal")):
        return "invalid host"
    try:
        ipaddress.ip_address(host)
        return "invalid host"          # bare IP addresses are not citable sources
    except ValueError:
        pass
    bare = host[4:] if host.startswith("www.") else host
    if any(bare == b or bare.endswith("." + b) for b in blocklist):
        return "blocked domain"
    if len((content or "").strip()) < min_chars:
        return "too little text"
    return ""


@dataclass
class WebCheck:
    """Gate settings. `rerank_fn(query, texts)` returns scores, or None when no reranker is loaded."""
    rerank_fn: Optional[Callable[[str, List[str]], Optional[List[float]]]] = None
    min_relevance: float = -4.0
    dedup_threshold: float = 0.85
    blocklist: Sequence[str] = DEFAULT_BLOCKLIST
    min_chars: int = 80
    max_keep: int = 5


def check_results(results: List[WebResult], question: str, already: List[ScoredChunk],
                  check: WebCheck) -> tuple:
    """Run the three gates. Returns (kept ScoredChunks best first, {reason: dropped count})."""
    dropped: Dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    seen_urls = {normalize_url(sc.chunk.source) for sc in already if sc.chunk.file_type == "web"}
    seen_sh = [shingles(sc.chunk.text) for sc in already]
    candidates: List[ScoredChunk] = []
    for r, sc in zip(results, to_chunks(results)):
        reason = validate_source(r.url, r.content, check.blocklist, check.min_chars)
        if reason:
            drop(reason)
            continue
        key = normalize_url(r.url)
        sh = shingles(r.content)   # page text only: a different title does not make it new
        if key in seen_urls or any(jaccard(sh, other) >= check.dedup_threshold for other in seen_sh):
            drop("duplicate")
            continue
        seen_urls.add(key)
        seen_sh.append(sh)
        candidates.append(sc)
    if not candidates:
        return [], dropped

    scores = check.rerank_fn(question, [sc.chunk.text for sc in candidates]) if check.rerank_fn else None
    if scores is None:
        # No cross-encoder: keyword overlap with the question stands in (0..1 mapped to -10..10).
        scores = [keyword_overlap(question, sc.chunk.text) * 20 - 10 for sc in candidates]
    kept = []
    for sc, s in zip(candidates, scores):
        sc.rerank_score = float(s)
        if s < check.min_relevance:
            drop("low relevance")
        else:
            kept.append(sc)
    kept.sort(key=lambda sc: sc.rerank_score, reverse=True)
    if len(kept) > check.max_keep:
        dropped["over the limit"] = len(kept) - check.max_keep
    return kept[:check.max_keep], dropped


def run_search(search: TavilySearch, query: str, already: List[ScoredChunk], start_number: int,
               check: Optional[WebCheck] = None, question: Optional[str] = None) -> tuple:
    """Search, check the results, and format the survivors as numbered sources.

    Returns (source text for the model, kept chunks, record). Numbers start at `start_number` so
    citations stay unique next to the document passages. Relevance is scored against `question`
    (the standalone user question) when given, else the search query. A failed search is an empty
    result with the error on the record, never an exception.
    """
    check = check or WebCheck()
    rec = WebSearchRecord(query=query)
    t0 = time.perf_counter()
    try:
        results = search.search(query)
    except WebSearchError as exc:
        rec.error = str(exc)
        rec.ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning("web search failed", extra={"data": {"query": query, "error": rec.error}})
        return f"Web search failed: {rec.error}. Answer from the numbered sources you already have.", [], rec
    rec.received = len(results)
    new, rec.dropped = check_results(results, question or query, already, check)
    rec.ms = round((time.perf_counter() - t0) * 1000, 1)
    rec.results, rec.urls = len(new), [sc.chunk.source for sc in new]
    logger.info("web search", extra={"data": {"query": query, "received": rec.received,
                                               "kept": rec.results, "dropped": rec.dropped, "ms": rec.ms}})
    if not new:
        why = f" ({rec.received} found, none passed the source and relevance checks)" if rec.received else ""
        return f"The web search returned no usable results{why}.", [], rec
    blocks = [f"[{n}] ({sc.chunk.source})\n{sc.chunk.text}" for n, sc in enumerate(new, start_number)]
    return "Web results, cite them by number like the other sources:\n\n" + "\n\n".join(blocks), new, rec


run_tool_call = run_search   # the model's web_search tool calls go through the same checks


__all__ = ["TavilySearch", "WebResult", "WebSearchRecord", "WebSearchError", "WebCheck", "TOOL_SPEC",
           "TOOL_NAME", "to_chunks", "check_results", "normalize_url", "validate_source", "run_search",
           "run_tool_call"]
