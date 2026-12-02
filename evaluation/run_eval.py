"""
evaluation/run_eval.py

Reproducible benchmarks for the Hybrid RAG system.

    python -m evaluation.run_eval retrieval            # retrieval configs, no API calls
    python -m evaluation.run_eval retrieval --legacy   # also score the original pipeline (--classic)
    python -m evaluation.run_eval answers --limit 28   # full engine with the configured LLM
    python -m evaluation.run_eval thresholds           # rerank score distribution (no-answer tuning)

Results are written to evaluation/results/<mode>_<timestamp>.json and a
Markdown table is printed. Nothing here is hard-coded: every number comes
from running the code on the documents in ./data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List

if sys.platform == "win32":
    for _m in ("torchvision", "torchaudio"):
        sys.modules.setdefault(_m, None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "gold_dataset.json"
RESULTS = ROOT / "results"
K = 5


def load_items(path: Path = DATASET) -> List[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return 0.0


def _engine(storage: str | None = None):
    from core.config import Settings
    from core.rag_engine import RAGEngine

    s = Settings.from_env()
    if storage:
        s.storage_dir = Path(storage)
        s.index_dir = s.storage_dir / "idx"
    e = RAGEngine(s)
    e.start(sync=True)
    return e


def search_question(it: dict) -> str:
    """Follow-ups are resolved with the heuristic planner (no LLM) in retrieval mode."""
    return it["question"]


def score_rows(items: List[dict], fn: Callable[[dict], List[dict]]) -> List[dict]:
    rows = []
    for it in items:
        t = time.perf_counter()
        retrieved = fn(it)
        ms = (time.perf_counter() - t) * 1000
        rel = M.relevance_vector(retrieved, it["evidence"])
        n = len(it["evidence"])
        rows.append({"id": it["id"], "type": it["type"], "n_evidence": n, "ms": ms,
                     f"P@{K}": M.precision_at_k(rel, K), f"R@{K}": M.recall_at_k(rel, K, n),
                     "R@1": M.recall_at_k(rel, 1, n), "MRR": M.reciprocal_rank(rel),
                     f"NDCG@{K}": M.ndcg_at_k(rel, K, n),
                     "top": [f"{r['source'][:18]}:{r.get('page')}" for r in retrieved[:3]]})
    return rows


def run_retrieval(args) -> dict:
    from core.query import QueryAnalyzer
    from core.retrieval import RetrievalOptions

    items = load_items()
    t0 = time.perf_counter()
    e = _engine(args.storage)
    print(f"index ready: {e.index.size} chunks ({time.perf_counter() - t0:.1f}s)")
    idx = e.index
    heuristic = QueryAnalyzer(None, e.analyzer.acronyms)

    def as_dicts(chunks):
        return [{"source": c.chunk.source, "text": c.chunk.text, "page": c.chunk.page} for c in chunks]

    def turns(it):
        return [{"role": "user", "content": h} for h in it.get("history", [])] + \
               [{"role": "assistant", "content": "(answer)"}] if it.get("history") else []

    def dense(it):
        return [{"source": idx.chunks[i].source, "text": idx.chunks[i].text, "page": idx.chunks[i].page}
                for i, _ in idx.dense_search(it["question"], K)]

    def bm25(it):
        return [{"source": idx.chunks[i].source, "text": idx.chunks[i].text, "page": idx.chunks[i].page}
                for i, _ in idx.sparse_search(it["question"], K)]

    base = replace(e.opts, top_k=K)

    def hybrid(opts, planner=False):
        def fn(it):
            if planner:
                plan = heuristic.plan(it["question"], turns(it))
                res = e.retriever.retrieve(plan.search_queries, opts, rerank_query=plan.standalone)
            else:
                res = e.retriever.retrieve([it["question"]], opts)
            return as_dicts(res.chunks)
        return fn

    configs: Dict[str, Callable] = {
        "dense_only": dense,
        "bm25_only": bm25,
        "hybrid_rrf": hybrid(replace(base, fusion="rrf", rerank=False)),
        "hybrid_weighted": hybrid(replace(base, fusion="weighted", rerank=False)),
    }
    # reranker memory / cold load
    m0 = rss_mb()
    t = time.perf_counter()
    e.reranker.score("warmup", ["warmup"])
    rerank_load = {"load_s": round(time.perf_counter() - t, 2), "rss_delta_mb": round(rss_mb() - m0, 1)}
    configs.update({
        "hybrid_rrf+rerank": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=1.0)),
        "hybrid_weighted+rerank": hybrid(replace(base, fusion="weighted", rerank=True, rerank_weight=1.0)),
        "rrf+rerank pool=10": hybrid(replace(base, fusion="rrf", rerank=True, rerank_pool=10, rerank_weight=1.0)),
        "rrf+rerank pool=30": hybrid(replace(base, fusion="rrf", fetch_k=30, rerank=True, rerank_pool=30, rerank_weight=1.0)),
        "rrf+rerank blend w=0.3": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.3)),
        "rrf+rerank blend w=0.5": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.5)),
        "rrf+rerank blend w=0.7": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.7)),
        "full no-rerank (planner+rrf)": hybrid(replace(base, fusion="rrf", rerank=False), planner=True),
        "full (planner+rrf+rerank w=1)": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=1.0), planner=True),
        "full (planner+rrf+rerank w=0.5)": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.5), planner=True),
        "full w=0.5 pool=10": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.5, rerank_pool=10), planner=True),
        "full w=0.5 pool=12": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.5, rerank_pool=12), planner=True),
        "full w=0.5 pool=15": hybrid(replace(base, fusion="rrf", rerank=True, rerank_weight=0.5, rerank_pool=15), planner=True),
    })

    if args.legacy:
        configs = {"legacy (before)": legacy_fn(), **configs}

    out = {"dataset": str(DATASET.name), "k": K, "chunks": idx.size, "reranker_load": rerank_load,
           "configs": {}, "per_question": {}}
    for name, fn in configs.items():
        fn(items[0])  # warm model/kernels so latency reflects steady state
        e.reranker.clear_cache()  # every config pays for its own cross-encoder calls
        rows = score_rows(items, fn)
        out["configs"][name] = M.summarize_retrieval(rows, K)
        out["configs"][name]["by_type_R@5"] = {
            t: round(M.mean([r[f"R@{K}"] for r in rows if r["type"] == t and r["n_evidence"]]), 3)
            for t in sorted({r["type"] for r in rows}) if t != "no_answer"}
        out["per_question"][name] = rows
        print(f"  {name:28s} {out['configs'][name]}")
    return out


def legacy_fn():
    """The original retrieval path (LangChain FAISS + BM25 + RRF in pipeline/search.py)."""
    from core.engine import load_existing_pipeline
    from pipeline.search import detailed_hybrid_retrieve

    vs, bm25, chunks = load_existing_pipeline("./data", "./faiss_index", {"top_k": K})
    if vs is None:
        raise SystemExit("legacy index ./faiss_index not found (run `python main.py --classic` once)")

    def fn(it):
        docs, _ = detailed_hybrid_retrieve(it["question"], vs, bm25, top_k=K)
        return [{"source": Path(d.metadata.get("source", "")).name, "text": d.page_content,
                 "page": d.metadata.get("page")} for d in docs[:K]]
    return fn


def run_answers(args) -> dict:
    items = load_items()
    if args.only:
        items = [it for it in items if it["id"] in args.only.split(",") or it["type"] in args.only.split(",")]
    items = items[: args.limit]
    e = _engine(args.storage)
    if args.provider:
        e.llm.preferred = args.provider
    e.warmup()
    rows = []
    for n_item, it in enumerate(items):
        if n_item and args.pause:
            time.sleep(args.pause)  # free tiers throttle back-to-back calls, which would skew latency
        conv = e.new_conversation(f"eval {it['id']}")
        for h in it.get("history", []):
            e.ask(h, conv["id"])
        t = time.perf_counter()
        try:
            a = e.ask(it["question"], conv["id"])
        except Exception as exc:  # recorded, never hidden
            rows.append({"id": it["id"], "type": it["type"], "error": str(exc)[:200]})
            continue
        ms = (time.perf_counter() - t) * 1000
        expect_nf = bool(it.get("expect_not_found"))
        row = {
            "id": it["id"], "type": it["type"], "mode": a.mode, "ms": round(ms),
            "not_found_correct": (a.mode == "not_found") == expect_nf,
            "correctness": None if expect_nf else M.keyword_correctness(a.text, it["answer_keywords"]),
            "citation_correctness": None if expect_nf else M.citation_correctness(a.citations, it["evidence"]),
            "faithfulness": None if expect_nf or a.mode != "llm" else a.citation_support,
            "context_relevance": None if expect_nf else M.context_relevance(a.context, it["evidence"]),
            "uncited_sentences": a.uncited_sentences, "invalid_citations": len(a.invalid_citations),
            "prompt_tokens": a.llm.get("prompt_tokens"), "completion_tokens": a.llm.get("completion_tokens"),
            "provider": a.llm.get("provider"), "model": a.llm.get("model"),
            "fallback": a.llm.get("fallback_used"), "ttft_ms": a.llm.get("ttft_ms"),
            "stage_ms": a.stage_ms, "rewritten": a.plan.get("standalone") if a.plan.get("rewritten") else None,
            "answer": a.text[:400],
        }
        rows.append(row)
        print(f"  {it['id']:4s} {a.mode:10s} {ms:7.0f}ms corr={row['correctness']} cite={row['citation_correctness']}"
              f" nf_ok={row['not_found_correct']}")
        e.delete_conversation(conv["id"])
    ok = [r for r in rows if "error" not in r]
    ans = [r for r in ok if r["correctness"] is not None]
    summary = {
        "questions": len(rows), "errors": len(rows) - len(ok),
        "correctness": round(M.mean([r["correctness"] for r in ans]), 3),
        "citation_correctness": round(M.mean([r["citation_correctness"] for r in ans]), 3),
        "faithfulness": round(M.mean([r["faithfulness"] for r in ans if r["faithfulness"] is not None]), 3),
        "context_relevance": round(M.mean([r["context_relevance"] for r in ans]), 3),
        "not_found_accuracy": round(M.mean([1.0 if r["not_found_correct"] else 0.0 for r in ok]), 3),
        "false_not_found": sum(1 for r in ans if r["mode"] == "not_found"),
        "p50_ms": round(M.percentile([r["ms"] for r in ok], 50)),
        "p95_ms": round(M.percentile([r["ms"] for r in ok], 95)),
        "avg_prompt_tokens": round(M.mean([r["prompt_tokens"] for r in ok if r["prompt_tokens"]])),
        "avg_completion_tokens": round(M.mean([r["completion_tokens"] for r in ok if r["completion_tokens"]])),
        "fallbacks": sum(1 for r in ok if r.get("fallback")),
        "providers": sorted({f"{r['provider']}/{r['model']}" for r in ok if r.get("provider")}),
    }
    print(json.dumps(summary, indent=2))
    return {"summary": summary, "rows": rows}


def run_thresholds(args) -> dict:
    """Top rerank score for answerable vs unanswerable questions (to set NO_ANSWER_SCORE)."""
    from core.retrieval import RetrievalOptions

    items = load_items()
    e = _engine(args.storage)
    out = []
    for it in items:
        res = e.retriever.retrieve([it["question"]], replace(e.opts, top_k=K, rerank=True, rerank_weight=1.0))
        top = res.chunks[0].rerank_score if res.chunks else None
        out.append({"id": it["id"], "type": it["type"], "top": round(top, 2) if top is not None else None})
        print(f"  {it['id']:4s} {it['type']:10s} top={top:.2f}")
    ans = [r["top"] for r in out if r["type"] != "no_answer"]
    neg = [r["top"] for r in out if r["type"] == "no_answer"]
    summary = {"answerable_min": min(ans), "answerable_p10": M.percentile(ans, 10),
               "no_answer_max": max(neg), "no_answer_scores": neg}
    print(summary)
    return {"summary": summary, "rows": out}


def main(argv=None):
    p = argparse.ArgumentParser(description="Hybrid RAG evaluation")
    p.add_argument("mode", choices=["retrieval", "answers", "thresholds"])
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--legacy", action="store_true", help="also score the original pipeline")
    p.add_argument("--only", help="comma-separated ids or types")
    p.add_argument("--provider", help="force a provider for answers mode (no silent switching)")
    p.add_argument("--storage", help="storage dir (default: STORAGE_DIR)")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--pause", type=float, default=0.0,
                   help="answers mode: seconds to wait between questions (avoids free-tier throttling)")
    args = p.parse_args(argv)
    import logging

    logging.basicConfig(level=logging.ERROR)
    fn = {"retrieval": run_retrieval, "answers": run_answers, "thresholds": run_thresholds}[args.mode]
    result = fn(args)
    result["mode"], result["timestamp"] = args.mode, time.strftime("%Y-%m-%d %H:%M:%S")
    if not args.no_save:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"saved {path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
