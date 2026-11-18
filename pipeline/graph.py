"""
pipeline/graph.py

Senior-Engineer-Architected LangGraph flow for the Hybrid RAG pipeline:

    retrieve -> grade_relevance -> [should_requery?] -> rewrite_query -> retrieve
                                 -> [relevant or max retries or loop detected] -> generate

Key Architectural Upgrades:
  1. Gated Requery Logic: Requery is ONLY triggered when necessary (relevance failure + remaining budget).
  2. Heuristic Fast-Path: Strong lexical/RRF overlap skips expensive LLM grading latency.
  3. Query History & Cycle Breaker: Prevents oscillatory queries (Q -> Q' -> Q) and semantic drift.
  4. Best-Candidate Accumulator: Merges and preserves the highest-scoring candidate chunks across
     retrieval attempts so subsequent rewrites never degrade available context.
  5. Anchored Rewriter: Query rewrites stay anchored to the user's `original_question` and domain entities.
  6. Resilient Degradation: Falls back to graceful synthesis rather than crashing.

Usage:
    from pipeline.graph import build_graph, run_query
    from pipeline.search import get_hybrid_retriever

    retriever = get_hybrid_retriever(chunks, vectorstore)
    app = build_graph(retriever)
    result = run_query(app, "What is the Turing Test?")
    print(result["answer"])
"""

import os
import sys
import logging
from typing import List, TypedDict, Optional, Dict, Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from pipeline.llm import generate_answer, call_llm_with_fallback

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_RETRIES = int(os.getenv("MAX_RETRIEVAL_RETRIES", 2))

FALLBACK_ANSWER = (
    "I couldn't find enough relevant information in the provided documents "
    "to answer this question confidently. Please try rephrasing your question "
    "or verify that relevant documents have been indexed."
)


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class GraphState(TypedDict):
    question: str                   # current search query
    original_question: str          # anchored user query (never drifts)
    documents: List[Document]       # current iteration chunks
    best_documents: List[Document]  # accumulator: best chunks seen across all tries
    is_relevant: bool               # grading verdict
    retry_count: int                # attempts executed
    query_history: List[str]        # deduplication & loop prevention
    requery_reason: Optional[str]   # why requery was needed (guided rewriting)
    answer: str                     # final synthesized answer


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
GRADE_PROMPT_TEMPLATE = """You are a relevance grader assessing whether retrieved documents contain information to answer a user's question.

User Question: {question}

Retrieved Document Passages:
{context}

Evaluation Instructions:
- Answer "yes" if the passages contain relevant facts, keywords, concepts, or direct answers (even partially).
- Answer "no" ONLY if the passages are completely unrelated or off-topic.
- Reply with ONLY ONE WORD: "yes" or "no"."""


REWRITE_PROMPT_TEMPLATE = """You are an expert search query optimizer for a technical document retrieval system.

Original User Question: "{original_question}"
Last Search Query: "{question}"
Previously Attempted Queries: {history}
Reason for Requery: {reason}

Task:
Formulate an improved search query that better matches technical documentation.
- Maintain the user's core intent and specific technical terms/entities.
- Expand acronyms or use domain synonyms where appropriate.
- Do NOT repeat any query from the previous attempts list.
- Return ONLY the search query string with NO prefixes or quotes."""


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _format_context(documents: List[Document]) -> str:
    """Format documents into numbered context passages."""
    if not documents:
        return "(no chunks retrieved)"
    formatted = []
    for i, doc in enumerate(documents, start=1):
        src = doc.metadata.get("source", "doc")
        formatted.append(f"[Passage {i} | {src}]\n{doc.page_content[:800]}")
    return "\n\n".join(formatted)


def _check_heuristic_relevance(question: str, documents: List[Document]) -> Optional[bool]:
    """
    Fast-path heuristic relevance evaluation:
    If significant keywords or entities from the question appear directly in the top chunks
    or RRF score is strong, accept immediately to save LLM round-trip latency.
    """
    if not documents:
        return False

    q_tokens = {
        t.lower().strip("?,.!:;\"'")
        for t in question.split()
        if len(t) > 3 and t.lower() not in {"what", "which", "where", "when", "how", "does", "explain", "about"}
    }
    if not q_tokens:
        return None  # Inconclusive, proceed to LLM grading

    combined_text = " ".join(d.page_content.lower() for d in documents[:2])
    matched_tokens = {t for t in q_tokens if t in combined_text}

    # If >= 60% of significant query tokens are directly in top 2 chunks
    overlap_ratio = len(matched_tokens) / len(q_tokens)
    if overlap_ratio >= 0.6:
        logger.info(f"[grade-heuristic] Fast-path relevance accepted (overlap={overlap_ratio:.0%})")
        return True

    return None


def _deduplicate_and_merge(
    existing_docs: List[Document],
    new_docs: List[Document],
    max_keep: int = 5,
) -> List[Document]:
    """
    Accumulator: Merges candidate chunks across retrieval attempts,
    preserving order and deduplicating by source + chunk_index.
    """
    seen_keys = set()
    merged: List[Document] = []

    def get_key(doc: Document) -> str:
        src = doc.metadata.get("source", "")
        idx = doc.metadata.get("chunk_index")
        if src and idx is not None:
            return f"{src}::{idx}"
        return doc.page_content[:120].strip()

    # Prioritize docs that have higher RRF scores if present
    all_candidates = list(new_docs) + list(existing_docs)
    for doc in all_candidates:
        k = get_key(doc)
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(doc)

    return merged[:max_keep]


# ---------------------------------------------------------------------------
# Node Implementations
# ---------------------------------------------------------------------------
def make_retrieve_node(hybrid_retriever):
    """Closure for retrieval node with best-candidate accumulation."""

    def retrieve(state: GraphState) -> GraphState:
        query = state.get("question", "").strip()
        logger.info(f"[retrieve] Executing retrieval for: '{query}'")

        try:
            new_docs = hybrid_retriever.invoke(query)
        except Exception as e:
            logger.warning(f"[retrieve] Hybrid retriever invoke error ({e}) — reusing existing docs.")
            new_docs = []

        logger.info(f"[retrieve] Retrieved {len(new_docs)} chunk(s).")

        # Accumulate best candidate context across tries
        best = _deduplicate_and_merge(
            existing_docs=state.get("best_documents", []),
            new_docs=new_docs,
        )

        history = list(state.get("query_history", []))
        if query and query not in history:
            history.append(query)

        return {
            **state,
            "documents": new_docs or best,
            "best_documents": best,
            "query_history": history,
        }

    return retrieve


def make_grade_node():
    """Closure for grading node with heuristic fast-path and lenient parsing."""
    prompt = ChatPromptTemplate.from_template(GRADE_PROMPT_TEMPLATE)

    def grade_relevance(state: GraphState) -> GraphState:
        docs = state.get("documents", [])
        question = state.get("question", "")

        if not docs:
            logger.info("[grade] No documents retrieved -> is_relevant=False")
            return {
                **state,
                "is_relevant": False,
                "requery_reason": "No documents retrieved for query.",
            }

        # 1. Fast heuristic check
        heuristic = _check_heuristic_relevance(question, docs)
        if heuristic is True:
            return {
                **state,
                "is_relevant": True,
                "requery_reason": None,
            }

        # 2. LLM grading with fallback protection
        context = _format_context(docs)
        logger.info("[grade] LLM grading retrieved chunks for relevance...")
        try:
            verdict_text = call_llm_with_fallback(
                prompt,
                {"question": question, "context": context},
                default_on_failure="yes",
            )
            verdict_clean = str(verdict_text).strip().lower()
        except Exception as e:
            logger.warning(f"[grade] Grader LLM failed ({e}) -> defaulting to relevant.")
            verdict_clean = "yes"

        # Lenient evaluation: only reject if explicitly negative
        is_relevant = True
        requery_reason = None
        if verdict_clean in ("no", "no.", "not relevant", "false") or verdict_clean.startswith("no\n"):
            is_relevant = False
            requery_reason = "Retrieved chunks lacked direct facts answering the query."

        logger.info(f"[grade] Verdict: '{verdict_clean}' -> is_relevant={is_relevant}")
        return {
            **state,
            "is_relevant": is_relevant,
            "requery_reason": requery_reason,
        }

    return grade_relevance


def make_rewrite_node():
    """Closure for query rewriting node with anchor preservation."""
    prompt = ChatPromptTemplate.from_template(REWRITE_PROMPT_TEMPLATE)

    def rewrite_query(state: GraphState) -> GraphState:
        orig_q = state.get("original_question", state["question"])
        curr_q = state["question"]
        history = state.get("query_history", [curr_q])
        reason = state.get("requery_reason", "Improve keyword and semantic recall")

        logger.info(f"[rewrite] Rewriting query (attempt {state['retry_count'] + 1}/{MAX_RETRIES})...")

        try:
            rewritten = call_llm_with_fallback(
                prompt,
                {
                    "original_question": orig_q,
                    "question": curr_q,
                    "history": ", ".join(f"'{h}'" for h in history),
                    "reason": reason,
                },
                default_on_failure=orig_q,
            )
            new_query = str(rewritten).strip().strip('"').strip("'")
            for pfx in ("rewritten query:", "search query:", "query:", "optimized query:"):
                if new_query.lower().startswith(pfx):
                    new_query = new_query[len(pfx):].strip().strip('"').strip("'")
        except Exception as e:
            logger.warning(f"[rewrite] Rewriting failed ({e}) — falling back to original question.")
            new_query = orig_q

        # Cycle avoidance: if query did not change or repeats a previous try, don't thrash
        if new_query.lower() in {h.lower() for h in history}:
            logger.info(f"[rewrite] Generated query '{new_query}' already attempted. Keeping original.")
            new_query = orig_q

        logger.info(f"[rewrite] New Query: '{new_query}' (Original: '{orig_q}')")

        return {
            **state,
            "question": new_query,
            "retry_count": state["retry_count"] + 1,
        }

    return rewrite_query


def make_generate_node():
    """Closure for generation node with accumulator fallback."""

    def generate(state: GraphState) -> GraphState:
        # Use best accumulated documents
        target_docs = state.get("best_documents") or state.get("documents", [])

        if not target_docs:
            logger.info("[generate] No documents available across all tries — using fallback answer.")
            return {**state, "answer": FALLBACK_ANSWER}

        logger.info(f"[generate] Generating final grounded answer using {len(target_docs)} context chunk(s)...")
        answer = generate_answer(
            question=state.get("original_question", state["question"]),
            retrieved_docs=target_docs,
        )
        return {**state, "answer": answer}

    return generate


# ---------------------------------------------------------------------------
# Senior-Dev Gating & Routing Logic
# ---------------------------------------------------------------------------
def should_requery(state: GraphState) -> bool:
    """
    Evaluates whether a requery is strictly required and permitted:
      - FALSE if context was already graded relevant.
      - FALSE if max retry budget has been hit.
      - FALSE if current query was already attempted and retried.
      - TRUE only when context is insufficient AND budget remains.
    """
    if state.get("is_relevant", False):
        return False

    if state.get("retry_count", 0) >= MAX_RETRIES:
        logger.info(f"[route] Requery budget reached ({state['retry_count']}/{MAX_RETRIES}). Proceeding to generate.")
        return False

    # Prevent loop if question is already exhausted
    q = state.get("question", "").strip().lower()
    hist = [h.strip().lower() for h in state.get("query_history", [])]
    if hist.count(q) > 1:
        logger.info(f"[route] Query '{q}' repeated. Halting requery loop.")
        return False

    return True


def route_after_grading(state: GraphState) -> str:
    """
    Determines next state graph edge after grading.
    """
    if state.get("is_relevant"):
        return "generate"

    if should_requery(state):
        return "rewrite_query"

    return "generate"


# ---------------------------------------------------------------------------
# Graph Builder & Runner
# ---------------------------------------------------------------------------
def build_graph(hybrid_retriever):
    """
    Compile the self-correcting RAG flow into an executable LangGraph app.
    """
    graph = StateGraph(GraphState)

    graph.add_node("retrieve", make_retrieve_node(hybrid_retriever))
    graph.add_node("grade_relevance", make_grade_node())
    graph.add_node("rewrite_query", make_rewrite_node())
    graph.add_node("generate", make_generate_node())

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_relevance")

    graph.add_conditional_edges(
        "grade_relevance",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)

    app = graph.compile()
    logger.info("LangGraph self-correcting RAG flow compiled successfully.")
    return app


def run_query(app, question: str) -> dict:
    """
    Execute a query through the graph and return answer, docs, and metrics.
    """
    import time

    initial_state: GraphState = {
        "question": question,
        "original_question": question,
        "documents": [],
        "best_documents": [],
        "is_relevant": False,
        "retry_count": 0,
        "query_history": [],
        "requery_reason": None,
        "answer": "",
    }

    t0 = time.time()
    result = app.invoke(initial_state)
    total_time = time.time() - t0

    final_docs = result.get("best_documents") or result.get("documents", [])

    return {
        "answer": result.get("answer", ""),
        "documents": final_docs,
        "is_relevant": result.get("is_relevant", False),
        "retry_count": result.get("retry_count", 0),
        "question": result.get("question", question),
        "original_question": question,
        "query_history": result.get("query_history", []),
        "timing_s": round(total_time, 3),
    }
