"""
core/rag_engine.py

`RAGEngine` is the single service the TUI (and the REST API / CLI) talks to.
It owns the index, retriever, LLM client, conversation store and memory, and
runs one question through an explicit state machine:

    UNDERSTANDING QUERY -> [REWRITING QUERY] -> SEARCHING KNOWLEDGE BASE
    -> HYBRID RETRIEVAL -> [RERANKING CONTEXT] -> ANALYZING EVIDENCE
    -> [corrective rewrite + re-search when evidence is weak]
    -> GENERATING RESPONSE -> [SEARCHING THE WEB -> GENERATING RESPONSE] -> DONE

Web search is a real tool call: when TAVILY_API_KEY is set, the answering model
is offered a `web_search` function. If it calls it, the engine runs the search,
returns the results as new numbered sources and lets the model finish. Without
the key the tool is never offered and the pipeline is documents-only.

Stage events are emitted only when the step actually starts, with real
timestamps, so the UI never shows fake progress. The engine never touches
the terminal; it reports through an `on_event` callback.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from core.answer import ParsedAnswer, build_messages, citation_support, not_found_message, parse_answer
from core.config import Settings
from core.index import Embedder, HybridIndex, IndexReport
from core.memory import ConversationStore, MemoryManager
from core.providers import LLMCancelled, LLMClient, LLMError, LLMResult, from_settings
from core.query import QueryAnalyzer, QueryPlan, build_acronym_map
from core.retrieval import Reranker, RetrievalOptions, Retriever, ScoredChunk, select_context
from core.websearch import TOOL_NAME, TOOL_SPEC, TavilySearch, WebCheck, run_search
from storage.db import Database

logger = logging.getLogger(__name__)

STAGES = ("UNDERSTANDING QUERY", "REWRITING QUERY", "SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL",
          "RERANKING CONTEXT", "ANALYZING EVIDENCE", "SEARCHING THE WEB", "GENERATING RESPONSE")

EventFn = Callable[[dict], None]


def best_rerank(chunks: List[ScoredChunk]) -> Optional[float]:
    scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
    return max(scores) if scores else None


class QueryCancelled(Exception):
    pass


@dataclass
class Answer:
    question: str
    text: str
    mode: str  # "llm" | "not_found" | "extractive" (LLM unavailable)
    citations: List[dict] = field(default_factory=list)
    context: List[dict] = field(default_factory=list)
    invalid_citations: List[int] = field(default_factory=list)
    uncited_sentences: int = 0
    auto_cited: int = 0
    pruned_citations: int = 0
    citation_support: float = 0.0
    plan: Dict = field(default_factory=dict)
    retrieval: Dict = field(default_factory=dict)
    memory: Dict = field(default_factory=dict)
    stage_ms: Dict[str, float] = field(default_factory=dict)
    llm: Dict = field(default_factory=dict)
    web: List[dict] = field(default_factory=list)  # one entry per web_search tool call
    total_ms: float = 0.0
    error: str = ""

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("question")
        d.pop("text")
        return d


class RAGEngine:
    def __init__(self, settings: Optional[Settings] = None, db: Optional[Database] = None,
                 llm: Optional[LLMClient] = None, embed_fn=None, rerank_fn=None,
                 web: Optional[TavilySearch] = None):
        self.settings = settings or Settings.from_env()
        s = self.settings
        self.db = db or Database(s.db_path)
        self.embedder = Embedder(self.db, s.embedding_model, s.embedding_device, s.embedding_batch_size,
                                 encode_fn=embed_fn)
        self.index = HybridIndex(self.db, self.embedder, s.index_dir, s.chunk_size, s.chunk_overlap)
        self.reranker = Reranker(s.reranker_model, s.embedding_device, score_fn=rerank_fn)
        self.retriever = Retriever(self.index, self.reranker)
        self.llm = llm if llm is not None else from_settings(s)
        self.store = ConversationStore(self.db)
        self.memory = MemoryManager(self.store, s.short_term_token_budget, s.summarize_after_messages,
                                    s.history_retrieval_k)
        self.analyzer = QueryAnalyzer(self.llm)
        self.web = web if web is not None else TavilySearch(max_results=s.web_max_results,
                                                            depth=s.web_search_depth)
        saved_web = self.db.get_state("web_search")
        self.web_enabled = s.web_search if saved_web is None else bool(saved_web)
        self.opts = RetrievalOptions(
            top_k=s.top_k, fetch_k=s.fetch_k, fusion=s.fusion, semantic_weight=s.semantic_weight,
            keyword_weight=s.keyword_weight, rrf_k=s.rrf_k, rerank=s.rerank, rerank_pool=s.rerank_pool, rerank_weight=s.rerank_weight,
            dedup_threshold=s.dedup_threshold, max_chunks_per_source=s.max_chunks_per_source)
        self._apply_overrides(self.db.get_state("settings_overrides", {}) or {})
        if self.llm is not None:  # provider/model chosen with /model in an earlier session
            pref = self.db.get_state("preferred_provider")
            if pref and pref in getattr(self.llm, "order", []):
                self.llm.preferred = pref
            gen = self.db.get_state("generation_model")
            if gen and hasattr(self.llm, "role_models"):
                self.llm.role_models["generation"] = gen
        self._query_lock = threading.Lock()
        self.last_answer: Optional[Answer] = None
        self.recovery_notes: List[str] = []

    # ------------------------------------------------------------------ lifecycle
    def start(self, sync: bool = True, progress: Optional[Callable[[dict], None]] = None,
              cancel: Optional[threading.Event] = None) -> Optional[IndexReport]:
        """Open storage, recover the previous session, load and (optionally) sync the index."""
        migrated = self.store.migrate_json(self.settings.storage_dir / "conversations")
        if migrated:
            self.recovery_notes.append(f"Imported {migrated} conversation(s) from the old JSON store.")
        inflight = self.db.get_state("inflight_query")
        if inflight:
            self.recovery_notes.append(f"The previous session ended while answering: \"{inflight['question'][:80]}\"."
                                       " It was not saved; ask again if needed.")
            self.db.delete_state("inflight_query")
        if self.db.get_state("indexing_in_progress"):
            self.recovery_notes.append("Indexing was interrupted last time; the index is being re-synced.")
        self.index.load()
        self.analyzer.acronyms = build_acronym_map(c.text for c in self.index.chunks)
        if not sync:
            return None
        # A quick size/mtime scan first: the full sync (and the "indexing" state in the UI) runs
        # only when a file was added, changed or removed, or the last indexing was interrupted.
        pending = self.index.pending_changes(self.settings.data_dir)
        if not pending and not self.db.get_state("indexing_in_progress"):
            return None
        return self.sync(progress, cancel)

    def sync(self, progress=None, cancel=None) -> IndexReport:
        self.db.set_state("indexing_in_progress", True)
        try:
            report = self.index.sync(self.settings.data_dir, progress=progress, cancel=cancel)
        finally:
            self.db.delete_state("indexing_in_progress")
        self.analyzer.acronyms = build_acronym_map(c.text for c in self.index.chunks)
        return report

    def warmup(self) -> None:
        """Load the embedding and reranker models so the first question is fast."""
        if self.index.size:
            self.embedder.embed_query("warmup")
            if self.opts.rerank:
                self.reranker.score("warmup", ["warmup"])
        if self.llm is not None:
            self.llm.prewarm()

    # ------------------------------------------------------------------ web search
    @property
    def web_available(self) -> bool:
        """The web_search tool is offered to the model only when this is True."""
        return bool(self.web_enabled and self.web.configured and self.settings.web_max_calls > 0
                    and self.llm is not None)

    def _web_check(self) -> WebCheck:
        s = self.settings
        return WebCheck(rerank_fn=self.reranker.score if self.opts.rerank else None,
                        min_relevance=s.web_min_relevance, dedup_threshold=s.dedup_threshold,
                        blocklist=s.web_blocklist, max_keep=s.web_max_results)

    def _web_fallback(self, query: str, question: str, context: List[ScoredChunk], emit) -> tuple:
        """One engine-run search whose checked results are added after the document passages.
        Returns (new chunks, record dict)."""
        emit({"type": "web_search", "query": query, "reason": "fallback"})
        first = len(context) + 1
        _, new, rec = run_search(self.web, query, context, first, self._web_check(), question)
        emit({"type": "web_results", "query": query, "results": rec.results, "received": rec.received,
              "dropped": rec.dropped, "error": rec.error, "ms": rec.ms,
              "sources": [self._chunk_dict(n, sc) for n, sc in enumerate(new, first)]})
        return new, asdict(rec)

    def set_web_search(self, on: bool) -> None:
        self.web_enabled = on
        self.db.set_state("web_search", on)

    # ------------------------------------------------------------------ settings
    TUNABLE = {"top_k": int, "fetch_k": int, "fusion": str, "semantic_weight": float,
               "keyword_weight": float, "rerank": bool, "rerank_pool": int, "rerank_weight": float,
               "max_chunks_per_source": int, "dedup_threshold": float}

    def _apply_overrides(self, overrides: dict) -> None:
        for k, v in overrides.items():
            if k in self.TUNABLE:
                setattr(self.opts, k, v)

    def update_setting(self, key: str, raw: str) -> str:
        if key not in self.TUNABLE:
            raise KeyError(f"Unknown setting '{key}'. Tunable: {', '.join(self.TUNABLE)}")
        typ = self.TUNABLE[key]
        if typ is bool:
            value = raw.lower() in ("1", "true", "on", "yes")
        else:
            value = typ(raw)
        if key == "fusion" and value not in ("rrf", "weighted"):
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        if key in ("semantic_weight", "keyword_weight", "dedup_threshold", "rerank_weight") and not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
        if key in ("top_k", "fetch_k", "rerank_pool") and not 1 <= value <= 100:
            raise ValueError(f"{key} must be between 1 and 100")
        setattr(self.opts, key, value)
        if key == "top_k" and self.opts.fetch_k < value:
            self.opts.fetch_k = value
        overrides = self.db.get_state("settings_overrides", {}) or {}
        overrides[key] = value
        self.db.set_state("settings_overrides", overrides)
        return f"{key} = {value}"

    def reset_settings(self) -> None:
        self.db.set_state("settings_overrides", {})
        s = self.settings
        self.opts = RetrievalOptions(top_k=s.top_k, fetch_k=s.fetch_k, fusion=s.fusion,
                                     semantic_weight=s.semantic_weight, keyword_weight=s.keyword_weight,
                                     rrf_k=s.rrf_k, rerank=s.rerank, rerank_pool=s.rerank_pool, rerank_weight=s.rerank_weight,
                                     dedup_threshold=s.dedup_threshold,
                                     max_chunks_per_source=s.max_chunks_per_source)

    # ------------------------------------------------------------------ conversations
    def current_conversation(self) -> dict:
        cid = self.db.get_state("current_conversation")
        conv = self.store.get(cid) if cid else None
        if conv is None:
            convs = self.store.list()
            conv = convs[0] if convs else self.store.create()
            self.db.set_state("current_conversation", conv["id"])
        return conv

    def switch_conversation(self, cid: str) -> dict:
        conv = self.store.get(cid)
        if conv is None:
            raise KeyError(cid)
        self.db.set_state("current_conversation", cid)
        return conv

    def new_conversation(self, title: str = "New conversation") -> dict:
        conv = self.store.create(title)
        self.db.set_state("current_conversation", conv["id"])
        return conv

    def delete_conversation(self, cid: str) -> dict:
        self.store.delete(cid)
        if self.db.get_state("current_conversation") == cid:
            self.db.delete_state("current_conversation")
        return self.current_conversation()

    # ------------------------------------------------------------------ query
    def ask(self, question: str, conversation_id: Optional[str] = None,
            on_event: Optional[EventFn] = None, cancel: Optional[threading.Event] = None,
            persist: bool = True, force_web: bool = False) -> Answer:
        """Answer one question. `force_web` runs the web search even when the documents look strong
        (`/web <question>`)."""
        if force_web and not self.web_available:
            raise RuntimeError("Web search is unavailable: set TAVILY_API_KEY in .env and turn it on with /web on.")
        if not self._query_lock.acquire(blocking=False):
            raise RuntimeError("Another question is still being answered.")
        try:
            return self._ask(question, conversation_id, on_event or (lambda e: None),
                             cancel or threading.Event(), persist, force_web)
        finally:
            self._query_lock.release()

    def _ask(self, question: str, cid: Optional[str], emit: EventFn, cancel: threading.Event,
             persist: bool, force_web: bool = False) -> Answer:
        t_start = time.perf_counter()
        cid = cid or self.current_conversation()["id"]
        stage_ms: Dict[str, float] = {}
        current = {"name": None, "t": t_start}

        def stage(name: str) -> None:
            if cancel.is_set():
                raise QueryCancelled()
            now_ = time.perf_counter()
            if current["name"]:
                stage_ms[current["name"]] = stage_ms.get(current["name"], 0.0) + (now_ - current["t"]) * 1000
            current.update(name=name, t=now_)
            emit({"type": "stage", "stage": name, "elapsed": now_ - t_start})

        def close_stage() -> None:
            if current["name"]:
                stage_ms[current["name"]] = stage_ms.get(current["name"], 0.0) + \
                    (time.perf_counter() - current["t"]) * 1000
                current["name"] = None

        if persist:
            self.db.set_state("inflight_query", {"question": question, "conversation": cid})
        try:
            # 1. understand
            stage("UNDERSTANDING QUERY")
            turns = self.memory.recent_turns(cid)
            memory_text, memory_stats = self.memory.build_context(cid, question)
            from core.query import needs_followup_resolution

            if needs_followup_resolution(question, bool(turns)) and self.llm is not None:
                stage("REWRITING QUERY")
            plan = self.analyzer.plan(question, turns, cancel=cancel)
            emit({"type": "plan", "standalone": plan.standalone, "queries": plan.search_queries,
                  "rewritten": plan.rewritten, "decomposed": plan.decomposed, "expansions": plan.expansions})

            use_web = self.web_available
            if not self.index.size and not use_web:
                close_stage()
                return self._finish(question, cid, Answer(
                    question, "No documents are indexed yet. Put PDF, TXT, MD, DOCX, CSV or XLSX files in the data "
                    "folder and run /documents sync.", "not_found", plan=asdict(plan),
                    memory=memory_stats, stage_ms=stage_ms), t_start, persist, emit)

            if not self.index.size:  # nothing indexed, but the web is on: the web is the only source
                stage("SEARCHING THE WEB")
                web_new, rec = self._web_fallback(plan.standalone, plan.standalone, [], emit)
                if not web_new:
                    return self._web_not_found(question, cid, [], [rec], plan, {}, memory_stats, stage_ms,
                                               close_stage, t_start, persist, emit)
                stage("GENERATING RESPONSE")
                return self._generate(question, cid, web_new, memory_text, plan,
                                      {"web_fallback": "no documents", "web_results": len(web_new)},
                                      memory_stats, stage_ms, stage, close_stage, emit, cancel, t_start,
                                      persist, [rec])

            # 2. retrieve (stages emitted by the retriever as each step starts)
            result = self.retriever.retrieve(plan.search_queries, self.opts, rerank_query=plan.standalone,
                                             on_stage=stage)
            emit({"type": "retrieval", "stats": result.stats})

            # 3. analyze evidence, corrective loop once
            stage("ANALYZING EVIDENCE")
            # Grade on the best cross-encoder score: after blending with the fused rank, the first
            # chunk is not always the one the reranker liked most.
            top = best_rerank(result.chunks)
            corrective = None
            if top is not None and top < self.settings.weak_evidence_score:
                stage("REWRITING QUERY")
                corrective = self.analyzer.rewrite_for_search(plan.standalone, cancel=cancel)
                if corrective:
                    plan.search_queries.append(corrective)
                    retry = self.retriever.retrieve(plan.search_queries, self.opts,
                                                    rerank_query=plan.standalone, on_stage=stage)
                    new_top = best_rerank(retry.chunks)
                    retry.stats["corrective_query"] = corrective
                    if new_top is not None and new_top > top:
                        result, top = retry, new_top
                    emit({"type": "retrieval", "stats": result.stats})
                    stage("ANALYZING EVIDENCE")
            min_score = None
            if top is not None:
                min_score = max(self.settings.context_min_score, top - 10.0)
            context, ctx_stats = select_context(result.chunks, self.settings.context_token_budget, min_score)
            retrieval_stats = {**result.stats, **ctx_stats, "top_rerank_score": top}
            if corrective:
                retrieval_stats["corrective_query"] = corrective
            emit({"type": "context", "stats": retrieval_stats,
                  "sources": [self._chunk_dict(n, c) for n, c in enumerate(context, 1)]})

            # Relevance grading decides whether the web is needed: search only when the best
            # document passage is weak (or the user asked with /web). Web results pass source
            # validation, deduplication and the relevance check before they join the context.
            web_log: List[dict] = []
            weak = top is None or top < self.settings.web_fallback_score
            if use_web and (weak or force_web):
                unrelated = top is None or top < self.settings.no_answer_score
                stage("SEARCHING THE WEB")
                web_new, rec = self._web_fallback(plan.standalone, plan.standalone, context, emit)
                web_log.append(rec)
                retrieval_stats["web_fallback"] = "user asked" if force_web and not weak else "weak evidence"
                if unrelated and web_new:
                    context = []   # unrelated document passages would only distract from the web results
                elif unrelated:
                    return self._web_not_found(question, cid, context, web_log, plan, retrieval_stats,
                                               memory_stats, stage_ms, close_stage, t_start, persist, emit)
                context = context + web_new
                retrieval_stats["web_results"] = len(web_new)

            # Unrelated evidence: answer "not found" without the model.
            if top is not None and top < self.settings.no_answer_score and not use_web:
                close_stage()
                ans = Answer(question, not_found_message(
                    "The closest passages are unrelated to the question."), "not_found",
                    context=[self._chunk_dict(n, c) for n, c in enumerate(context, 1)],
                    plan=asdict(plan), retrieval=retrieval_stats, memory=memory_stats, stage_ms=stage_ms)
                return self._finish(question, cid, ans, t_start, persist, emit)

            # 4. generate (with the web_search tool when available)
            stage("GENERATING RESPONSE")
            return self._generate(question, cid, context, memory_text, plan, retrieval_stats, memory_stats,
                                  stage_ms, stage, close_stage, emit, cancel, t_start, persist, web_log)
        except (QueryCancelled, LLMCancelled):
            emit({"type": "cancelled"})
            raise QueryCancelled()
        finally:
            if persist:
                self.db.delete_state("inflight_query")

    def _web_not_found(self, question, cid, context, web_log, plan, retrieval_stats, memory_stats,
                       stage_ms, close_stage, t_start, persist, emit) -> Answer:
        close_stage()
        err = web_log[-1].get("error") if web_log else ""
        why = (f"The documents don't cover this and the web search failed ({err})." if err else
               "The documents don't cover this and no web result passed the source and relevance checks.")
        ans = Answer(question, not_found_message(why), "not_found",
                     context=[self._chunk_dict(n, c) for n, c in enumerate(context, 1)],
                     plan=asdict(plan), retrieval=retrieval_stats, memory=memory_stats, stage_ms=stage_ms,
                     web=web_log)
        return self._finish(question, cid, ans, t_start, persist, emit)

    def _generate(self, question, cid, context, memory_text, plan, retrieval_stats, memory_stats, stage_ms,
                  stage, close_stage, emit, cancel, t_start, persist, web_log=None) -> Answer:
        """Generation, streamed token by token. With web search on, the model may also call
        `web_search` (the fallback search counts toward WEB_SEARCH_MAX_CALLS); each call's checked
        results come back as new numbered sources in a tool message and the model is called again."""
        use_web = self.web_available
        sources: List[ScoredChunk] = list(context)
        web_log = list(web_log or [])
        messages = build_messages(question, context, memory_text, plan.standalone, web_tool=use_web)
        max_calls = self.settings.web_max_calls if use_web else 0
        rounds: List[LLMResult] = []
        choice = "auto"
        try:
            while True:
                can_call = len(web_log) < max_calls
                kw = {}
                if use_web:  # keep offering the schema so tool messages stay valid; "none" ends the loop
                    kw = {"tools": [TOOL_SPEC], "tool_choice": choice if can_call else "none"}
                res = self.llm.complete("generation", messages, stream=True, on_event=emit, cancel=cancel, **kw)
                rounds.append(res)
                calls = getattr(res, "tool_calls", None) or []
                if not calls or not can_call:
                    break
                if res.text:  # text streamed before the tool call is not the answer
                    emit({"type": "reset", "reason": "searching the web"})
                messages.append({"role": "assistant", "content": res.text or None, "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}} for c in calls]})
                stage("SEARCHING THE WEB")
                for c in calls:
                    if c["name"] != TOOL_NAME or len(web_log) >= max_calls:
                        messages.append({"role": "tool", "tool_call_id": c["id"],
                                         "content": "This tool is not available now. Answer with what you have."})
                        continue
                    try:
                        query = (json.loads(c["arguments"] or "{}") or {}).get("query") or plan.standalone
                    except (ValueError, AttributeError):
                        query = plan.standalone
                    emit({"type": "web_search", "query": query, "reason": "tool"})
                    first = len(sources) + 1
                    content, new, rec = run_search(self.web, str(query), sources, first, self._web_check(),
                                                   plan.standalone)
                    sources.extend(new)
                    web_log.append(asdict(rec))
                    emit({"type": "web_results", "query": query, "results": rec.results,
                          "received": rec.received, "dropped": rec.dropped, "error": rec.error, "ms": rec.ms, "sources": [self._chunk_dict(n, sc) for n, sc in enumerate(new, first)]})
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": content})
                choice = "auto"
                stage("GENERATING RESPONSE")
        except LLMCancelled:
            raise QueryCancelled()
        except LLMError as exc:
            close_stage()
            ans = self._extractive(question, sources, str(exc))
            ans.plan, ans.retrieval, ans.memory, ans.stage_ms = asdict(plan), retrieval_stats, memory_stats, stage_ms
            ans.web = web_log
            return self._finish(question, cid, ans, t_start, persist, emit)
        close_stage()
        llm_res = rounds[-1]
        retrieval_stats = dict(retrieval_stats)
        if web_log:
            retrieval_stats["web_results"] = sum(w["results"] for w in web_log)
            retrieval_stats["web_dropped"] = sum(sum(w.get("dropped", {}).values()) for w in web_log)
        text = llm_res.text or "NOT_FOUND The model did not produce an answer after searching."
        parsed = parse_answer(text, sources)
        llm_meta = self._llm_dict(llm_res)
        if len(rounds) > 1:  # tokens and time across every round of the tool loop
            llm_meta["prompt_tokens"] = sum(r.prompt_tokens for r in rounds)
            llm_meta["completion_tokens"] = sum(r.completion_tokens for r in rounds)
            llm_meta["latency_ms"] = round(sum(r.latency_ms for r in rounds), 1)
            llm_meta["rounds"] = len(rounds)
        ans = Answer(
            question=question,
            text=parsed.text if not parsed.not_found else not_found_message(parsed.text),
            mode="not_found" if parsed.not_found else "llm",
            citations=[asdict(c) for c in parsed.citations],
            context=[self._chunk_dict(n, c) for n, c in enumerate(sources, 1)],
            invalid_citations=parsed.invalid_citations,
            uncited_sentences=parsed.uncited_sentences,
            auto_cited=parsed.auto_cited, pruned_citations=parsed.pruned_citations,
            citation_support=round(citation_support(parsed), 3),
            plan=asdict(plan), retrieval=retrieval_stats, memory=memory_stats, stage_ms=stage_ms,
            llm=llm_meta, web=web_log,
        )
        return self._finish(question, cid, ans, t_start, persist, emit)

    def _finish(self, question: str, cid: str, ans: Answer, t_start: float, persist: bool,
                emit: EventFn) -> Answer:
        ans.total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        ans.stage_ms = {k: round(v, 1) for k, v in ans.stage_ms.items()}
        if persist:
            self.store.add_exchange(cid, question, ans.text, ans.meta())
        self.last_answer = ans
        logger.info("answer", extra={"data": {"mode": ans.mode, "total_ms": ans.total_ms,
                                               "citations": len(ans.citations),
                                               "provider": ans.llm.get("provider"),
                                               "web_searches": len(ans.web)}})
        emit({"type": "done", "answer": ans})
        return ans

    @staticmethod
    def _chunk_dict(n: int, sc: ScoredChunk) -> dict:
        c = sc.chunk
        return {"number": n, "chunk_id": c.id, "source": c.source, "page": c.page, "text": c.text,
                "rerank_score": sc.rerank_score, "fused_score": sc.score,
                "dense_rank": sc.dense_rank, "sparse_rank": sc.sparse_rank,
                "kind": "web" if c.file_type == "web" else "document"}

    @staticmethod
    def _llm_dict(r: LLMResult) -> dict:
        return {"provider": r.provider, "model": r.model, "fallback_used": r.fallback_used,
                "fallback_reason": r.fallback_reason, "latency_ms": round(r.latency_ms, 1),
                "ttft_ms": round(r.ttft_ms, 1) if r.ttft_ms else None,
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "tokens_estimated": r.tokens_estimated,
                "attempts": [asdict(a) for a in r.attempts]}

    def _extractive(self, question: str, context: List[ScoredChunk], error: str) -> Answer:
        """Honest degraded mode: no model answered, show the best passages verbatim."""
        lines = [f"**No language model could answer** ({error.split('. ', 1)[-1][:200]}).",
                 "", "Most relevant passages from your documents:", ""]
        for n, sc in enumerate(context[:3], 1):
            snippet = " ".join(sc.chunk.text.split())[:320]
            lines.append(f"- {snippet}… [{n}]")
        cites = [{"number": n, "chunk_id": sc.chunk.id, "source": sc.chunk.source, "page": sc.chunk.page,
                  "text": sc.chunk.text, "score": sc.rerank_score} for n, sc in enumerate(context[:3], 1)]
        return Answer(question, "\n".join(lines), "extractive", citations=cites,
                      context=[self._chunk_dict(n, c) for n, c in enumerate(context, 1)],
                      llm={"provider": None, "model": None, "error": error}, error=error)

    # ------------------------------------------------------------------ memory upkeep
    def maybe_summarize(self, cid: str) -> Optional[str]:
        if not self.memory.needs_summary(cid):
            return None
        try:
            return self.memory.summarize(cid, self.llm)
        except Exception as exc:
            logger.warning("summarization failed: %s", exc)
            return None

    def status(self) -> dict:
        docs = self.index.documents()
        return {
            "documents": sum(1 for d in docs if d["status"] == "indexed"),
            "failed": sum(1 for d in docs if d["status"] == "failed"),
            "chunks": self.index.size,
            "ready": self.index.ready,
            "model": self.llm.model_for(self.llm.primary(), "generation") if self.llm.primary() else None,
            "provider": self.llm.primary(),
            "embedder_loaded": self.embedder.loaded,
            "web_search": "on" if self.web_available else ("off" if self.web.configured else "no key"),
        }
