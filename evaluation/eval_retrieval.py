"""
evaluation/eval_retrieval.py

Retrieval Quality Evaluation Benchmark measuring:
- Recall@K (K=1, 3, 5)
- Precision@K
- Mean Reciprocal Rank (MRR)
- Keyword Coverage
- Query Latency (ms)

Compares:
1. Dense Retrieval (FAISS Vector Search)
2. Sparse Retrieval (BM25 Keyword Search)
3. Hybrid Retrieval (Reciprocal Rank Fusion - RRF)

Usage:
    python -m evaluation.eval_retrieval
    python evaluation/eval_retrieval.py
"""

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# On Windows, guard against optional audio/vision C-extensions before imports
if sys.platform == "win32":
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None
    if "torchaudio" not in sys.modules:
        sys.modules["torchaudio"] = None

import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path(__file__).parent / "eval_dataset.json"


# ---------------------------------------------------------------------------
# Metric Calculation Utilities (Unit-Testable)
# ---------------------------------------------------------------------------
def normalize_source_name(source: str) -> str:
    """Normalize file path or filename to pure lowercase base name."""
    if not source:
        return ""
    return Path(source).name.strip().lower()


def compute_recall_at_k(
    retrieved_docs: List[Document],
    target_sources: List[str],
    k: int = 4,
) -> float:
    """
    Compute Recall@K for retrieved documents against target sources.

    Recall@K = (Number of relevant target sources retrieved in top-K) / (Total target sources)
    """
    if not target_sources:
        return 1.0
    if not retrieved_docs or k <= 0:
        return 0.0

    top_docs = retrieved_docs[:k]
    retrieved_sources = {
        normalize_source_name(d.metadata.get("source", "")) for d in top_docs
    }
    targets_norm = {normalize_source_name(s) for s in target_sources}

    hits = len(targets_norm.intersection(retrieved_sources))
    return hits / len(targets_norm)


def compute_precision_at_k(
    retrieved_docs: List[Document],
    target_sources: List[str],
    k: int = 4,
) -> float:
    """
    Compute Precision@K:
    Proportion of top-K retrieved documents that come from relevant target sources.
    """
    if not retrieved_docs or k <= 0:
        return 0.0

    top_docs = retrieved_docs[:k]
    targets_norm = {normalize_source_name(s) for s in target_sources}

    relevant_hits = sum(
        1 for d in top_docs
        if normalize_source_name(d.metadata.get("source", "")) in targets_norm
    )
    return relevant_hits / len(top_docs)


def compute_mrr(
    retrieved_docs: List[Document],
    target_sources: List[str],
) -> float:
    """
    Compute Reciprocal Rank (RR):
    1 / (rank of first retrieved doc matching any target source), or 0.0 if not found.
    """
    if not retrieved_docs or not target_sources:
        return 0.0

    targets_norm = {normalize_source_name(s) for s in target_sources}
    for rank, doc in enumerate(retrieved_docs, start=1):
        doc_src = normalize_source_name(doc.metadata.get("source", ""))
        if doc_src in targets_norm:
            return 1.0 / rank

    return 0.0


def compute_keyword_coverage(
    retrieved_docs: List[Document],
    expected_keywords: List[str],
) -> float:
    """
    Compute term/keyword coverage in retrieved context text.
    """
    if not expected_keywords:
        return 1.0
    if not retrieved_docs:
        return 0.0

    combined_text = " ".join(d.page_content.lower() for d in retrieved_docs)
    matched = sum(1 for kw in expected_keywords if kw.lower() in combined_text)
    return matched / len(expected_keywords)


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------
def load_eval_dataset(dataset_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load evaluation questions and target sources from JSON dataset."""
    path = dataset_path or DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError(f"Invalid evaluation dataset in {path}")

    return data


# ---------------------------------------------------------------------------
# Core Evaluation Runner
# ---------------------------------------------------------------------------
def evaluate_retrievers(
    vectorstore,
    bm25_retriever,
    dataset: Optional[List[Dict[str, Any]]] = None,
    k_values: Optional[List[int]] = None,
    semantic_weight: float = 0.6,
    keyword_weight: float = 0.4,
) -> Dict[str, Any]:
    """
    Evaluate Dense vs Sparse vs Hybrid retrieval over the evaluation dataset.

    Returns:
        Structured dictionary containing per-query results and macro-averaged metrics.
    """
    from pipeline.search import detailed_hybrid_retrieve

    if dataset is None:
        dataset = load_eval_dataset()

    k_values = k_values or [1, 3, 5]
    max_k = max(k_values)

    modes = ["dense", "sparse", "hybrid"]
    metrics_summary: Dict[str, Dict[str, List[float]]] = {
        m: {
            "mrr": [],
            "coverage": [],
            "latency_ms": [],
            **{f"recall@{k}": [] for k in k_values},
            **{f"precision@{k}": [] for k in k_values},
        }
        for m in modes
    }

    per_query_results = []

    for item in dataset:
        query = item["query"]
        targets = item.get("target_sources", [])
        keywords = item.get("expected_keywords", [])

        row_result = {
            "id": item.get("id"),
            "query": query,
            "query_type": item.get("query_type", "general"),
            "targets": targets,
            "modes": {},
        }

        # 1. Dense (FAISS)
        t0 = time.time()
        dense_docs = vectorstore.similarity_search(query, k=max_k)
        dense_latency = (time.time() - t0) * 1000

        # 2. Sparse (BM25)
        t0 = time.time()
        sparse_docs = bm25_retriever.invoke(query)[:max_k]
        sparse_latency = (time.time() - t0) * 1000

        # 3. Hybrid (RRF Fusion)
        t0 = time.time()
        hybrid_docs, _ = detailed_hybrid_retrieve(
            query=query,
            vectorstore=vectorstore,
            bm25_retriever=bm25_retriever,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            top_k=max_k,
        )
        hybrid_latency = (time.time() - t0) * 1000

        mode_docs = {
            "dense": (dense_docs, dense_latency),
            "sparse": (sparse_docs, sparse_latency),
            "hybrid": (hybrid_docs, hybrid_latency),
        }

        for mode_name, (docs, lat) in mode_docs.items():
            mrr = compute_mrr(docs, targets)
            cov = compute_keyword_coverage(docs, keywords)

            metrics_summary[mode_name]["mrr"].append(mrr)
            metrics_summary[mode_name]["coverage"].append(cov)
            metrics_summary[mode_name]["latency_ms"].append(lat)

            mode_stats = {
                "mrr": round(mrr, 3),
                "coverage": round(cov, 3),
                "latency_ms": round(lat, 2),
            }

            for k in k_values:
                rec_k = compute_recall_at_k(docs, targets, k=k)
                prec_k = compute_precision_at_k(docs, targets, k=k)
                metrics_summary[mode_name][f"recall@{k}"].append(rec_k)
                metrics_summary[mode_name][f"precision@{k}"].append(prec_k)
                mode_stats[f"recall@{k}"] = round(rec_k, 3)
                mode_stats[f"precision@{k}"] = round(prec_k, 3)

            row_result["modes"][mode_name] = mode_stats

        per_query_results.append(row_result)

    # Compute macro-averages
    averaged_summary = {}
    for mode_name in modes:
        averaged_summary[mode_name] = {}
        for metric, values in metrics_summary[mode_name].items():
            averaged_summary[mode_name][metric] = round(
                sum(values) / len(values) if values else 0.0, 4
            )

    return {
        "dataset_size": len(dataset),
        "k_values": k_values,
        "macro_averages": averaged_summary,
        "per_query_results": per_query_results,
    }


def print_evaluation_report(results: Dict[str, Any]):
    """Pretty-print evaluation metrics table using Rich (or fallback ASCII)."""
    macro = results["macro_averages"]
    k_vals = results["k_values"]

    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich import box

        console = Console()
        console.print(Panel(
            f"[bold cyan]Hybrid RAG Retrieval Benchmark[/bold cyan]\n"
            f"[dim]Dataset: {results['dataset_size']} curated test queries • Measuring Recall@K, MRR & Latency[/dim]",
            border_style="cyan",
            box=box.ROUNDED,
        ))

        table = Table(
            title="Macro-Averaged Retrieval Quality Comparison",
            border_style="cyan",
            header_style="bold magenta",
            box=box.ROUNDED,
        )
        table.add_column("Retrieval Strategy", style="bold white", width=22)
        for k in k_vals:
            table.add_column(f"Recall@{k}", justify="center", width=12)
        table.add_column("MRR", justify="center", width=10)
        table.add_column("Keyword Cov.", justify="center", width=14)
        table.add_column("Latency (ms)", justify="right", width=14)

        labels = {
            "dense": "Dense (FAISS Vector)",
            "sparse": "Sparse (BM25 Keyword)",
            "hybrid": "Hybrid (RRF Fusion)",
        }

        for m in ["dense", "sparse", "hybrid"]:
            row = [labels[m]]
            for k in k_vals:
                val = macro[m].get(f"recall@{k}", 0.0)
                row.append(f"{val * 100:.1f}%")
            row.append(f"{macro[m].get('mrr', 0.0):.3f}")
            row.append(f"{macro[m].get('coverage', 0.0) * 100:.1f}%")
            row.append(f"{macro[m].get('latency_ms', 0.0):.1f} ms")
            table.add_row(*row)

        console.print(table)
        console.print()

    except ImportError:
        print("\n=== Macro-Averaged Retrieval Quality Comparison ===")
        print(f"{'Strategy':<24} | {'Recall@1':<9} | {'Recall@3':<9} | {'Recall@5':<9} | {'MRR':<7} | {'Latency':<10}")
        print("-" * 75)
        for m in ["dense", "sparse", "hybrid"]:
            r1 = macro[m].get("recall@1", 0.0) * 100
            r3 = macro[m].get("recall@3", 0.0) * 100
            r5 = macro[m].get("recall@5", 0.0) * 100
            mrr = macro[m].get("mrr", 0.0)
            lat = macro[m].get("latency_ms", 0.0)
            print(f"{m:<24} | {r1:>7.1f}% | {r3:>7.1f}% | {r5:>7.1f}% | {mrr:>5.3f} | {lat:>7.1f} ms")
        print("=" * 75)


def run_evaluation():
    """Main CLI entrypoint for running the retrieval evaluation."""
    from pipeline.embedding import get_embedding_model
    from pipeline.vectorstore import load_vectorstore
    from pipeline.search import build_bm25_retriever
    from pipeline.data_loader import load_documents
    from pipeline.text_splitter import split_documents

    print("[1/3] Loading embedding model and FAISS vectorstore...")
    embed = get_embedding_model()
    vs = load_vectorstore("./faiss_index", embedding_model=embed)

    print("[2/3] Loading documents & building BM25 index...")
    raw_docs = load_documents("./data")
    chunks = split_documents(raw_docs)
    bm25 = build_bm25_retriever(chunks, top_k=5)

    print(f"[3/3] Evaluating on dataset ({DEFAULT_DATASET_PATH.name})...")
    results = evaluate_retrievers(vs, bm25, k_values=[1, 3, 5])

    print_evaluation_report(results)
    return results


if __name__ == "__main__":
    run_evaluation()
