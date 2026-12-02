"""
core/rag_engine.py

`RAGEngine` is the single service the TUI (and the REST API / CLI) talks to.
It owns the index, retriever, LLM client, conversation store and memory, and
runs one question through an explicit state machine:

    UNDERSTANDING QUERY -> [REWRITING QUERY] -> SEARCHING KNOWLEDGE BASE
    -> HYBRID RETRIEVAL -> [RERANKING CONTEXT] -> ANALYZING EVIDENCE
    -> [corrective rewrite + re-search when evidence is weak]
    -> GENERATING RESPONSE -> DONE

Stage events are emitted only when the step actually starts, with real
timestamps, so the UI never shows fake progress. The engine never touches
the terminal; it reports through an `on_event` callback.
"""

from __future__ import annotations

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
from storage.db import Database

logger = logging.getLogger(__name__)

STAGES = ("UNDERSTANDING QUERY", "REWRITING QUERY", "SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL",
          "RERANKING CONTEXT", "ANALYZING EVIDENCE", "GENERATING RESPONSE")

EventFn = Callable[[dict], None]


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
    total_ms: float = 0.0
    error: str = ""

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("question")
        d.pop("text")
        return d


class RAGEngine:
    def __init__(self, settings: Optional[Settings] = None, db: Optional[Database] = None,
                 llm: Optional[LLMClient] = None, embed_fn=None, rerank_fn=None):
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
        report = self.sync(progress, cancel) if sync else None
        return report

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
            persist: bool = True) -> Answer:
        if not self._query_lock.acquire(blocking=False):
            raise RuntimeError("Another question is still being answered.")
        try:
            return self._ask(question, conversation_id, on_event or (lambda e: None),
                             cancel or threading.Event(), persist)
        finally:
            self._query_lock.release()

    def _ask(self, question: str, cid: Optional[str], emit: EventFn, cancel: threading.Event,
             persist: bool) -> Answer:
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

            if not self.index.size:
                close_stage()
                return self._finish(question, cid, Answer(
                    question, "No documents are indexed yet. Put PDF, TXT, MD, DOCX, CSV or XLSX files in the data "
                    "folder and run /documents sync.", "not_found", plan=asdict(plan),
                    memory=memory_stats, stage_ms=stage_ms), t_start, persist, emit)

            # 2. retrieve (stages emitted by the retriever as each step starts)
            result = self.retriever.retrieve(plan.search_queries, self.opts, rerank_query=plan.standalone,
                                             on_stage=stage)
            emit({"type": "retrieval", "stats": result.stats})

            # 3. analyze evidence, corrective loop once
            stage("ANALYZING EVIDENCE")
            top = result.chunks[0].rerank_score if result.chunks and result.chunks[0].rerank_score is not None else None
            corrective = None
            if top is not None and top < self.settings.weak_evidence_score:
                stage("REWRITING QUERY")
                corrective = self.analyzer.rewrite_for_search(plan.standalone, cancel=cancel)
                if corrective:
                    plan.search_queries.append(corrective)
                    retry = self.retriever.retrieve(plan.search_queries, self.opts,
                                                    rerank_query=plan.standalone, on_stage=stage)
                    new_top = retry.chunks[0].rerank_score if retry.chunks else None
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

            if top is not None and top < self.settings.no_answer_score:
                close_stage()
                ans = Answer(question, not_found_message(
                    "The closest passages are unrelated to the question."), "not_found",
                    context=[self._chunk_dict(n, c) for n, c in enumerate(context, 1)],
                    plan=asdict(plan), retrieval=retrieval_stats, memory=memory_stats, stage_ms=stage_ms)
                return self._finish(question, cid, ans, t_start, persist, emit)

            # 4. generate
            stage("GENERATING RESPONSE")
            messages = build_messages(question, context, memory_text, plan.standalone)
            try:
                llm_res = self.llm.complete("generation", messages, stream=True, on_event=emit, cancel=cancel)
            except LLMCancelled:
                raise QueryCancelled()
            except LLMError as exc:
                close_stage()
                ans = self._extractive(question, context, str(exc))
                ans.plan, ans.retrieval, ans.memory, ans.stage_ms = asdict(plan), retrieval_stats, memory_stats, stage_ms
                return self._finish(question, cid, ans, t_start, persist, emit)
            close_stage()
            parsed = parse_answer(llm_res.text, context)
            ans = Answer(
                question=question,
                text=parsed.text if not parsed.not_found else not_found_message(parsed.text),
                mode="not_found" if parsed.not_found else "llm",
                citations=[asdict(c) for c in parsed.citations],
                context=[self._chunk_dict(n, c) for n, c in enumerate(context, 1)],
                invalid_citations=parsed.invalid_citations,
                uncited_sentences=parsed.uncited_sentences,
                auto_cited=parsed.auto_cited, pruned_citations=parsed.pruned_citations,
                citation_support=round(citation_support(parsed), 3),
                plan=asdict(plan), retrieval=retrieval_stats, memory=memory_stats, stage_ms=stage_ms,
                llm=self._llm_dict(llm_res),
            )
            return self._finish(question, cid, ans, t_start, persist, emit)
        except (QueryCancelled, LLMCancelled):
            emit({"type": "cancelled"})
            raise QueryCancelled()
        finally:
            if persist:
                self.db.delete_state("inflight_query")

    def _finish(self, question: str, cid: str, ans: Answer, t_start: float, persist: bool,
                emit: EventFn) -> Answer:
        ans.total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        ans.stage_ms = {k: round(v, 1) for k, v in ans.stage_ms.items()}
        if persist:
            self.store.add_exchange(cid, question, ans.text, ans.meta())
        self.last_answer = ans
        logger.info("answer", extra={"data": {"mode": ans.mode, "total_ms": ans.total_ms,
                                               "citations": len(ans.citations),
                                               "provider": ans.llm.get("provider")}})
        emit({"type": "done", "answer": ans})
        return ans

    @staticmethod
    def _chunk_dict(n: int, sc: ScoredChunk) -> dict:
        c = sc.chunk
        return {"number": n, "chunk_id": c.id, "source": c.source, "page": c.page, "text": c.text,
                "rerank_score": sc.rerank_score, "fused_score": sc.score,
                "dense_rank": sc.dense_rank, "sparse_rank": sc.sparse_rank}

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
        }
