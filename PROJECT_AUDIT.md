# Project Audit: Hybrid RAG (pre-upgrade baseline)

Audit date: 2026-11-30. Commit audited: `cc736e5` (branch `main`, clean tree).
Scope: every Python module, tests, evaluation harness, docs, config and data in the repo.

## 1. Current architecture

```
main.py (argparse) ──> ui/tui.py (Rich REPL, 855 lines)
                         │
                         ├── load_tui_pipeline(): file-name+mtime check, full rebuild on any change
                         ├── fast mode:  pipeline.search.detailed_hybrid_retrieve -> pipeline.llm.stream_answer
                         └── graph mode: pipeline.graph (LangGraph: retrieve -> grade -> rewrite? -> generate)
core/engine.py     pipeline orchestration helpers (index build/load, run/stream query)
core/config.py     AppConfig dataclass (read from env at import, never validated, mostly unused)
pipeline/
  data_loader.py   PDF (PyPDF, optional vision), TXT, CSV, XLSX, DOCX, images (vision/OCR)
  text_splitter.py RecursiveCharacterTextSplitter 1000/150
  embedding.py     HuggingFace all-MiniLM-L6-v2 (CUDA auto), normalized
  vectorstore.py   LangChain FAISS (IndexFlatL2), pickle docstore
  search.py        BM25Retriever, vector retriever, EnsembleRetriever, weighted RRF
  graph.py         LangGraph CRAG-style loop with heuristic + LLM grading
  llm.py           OpenRouter (ChatOpenAI) / Groq (ChatGroq), retry, silent fallback
  api_endpoint.py  http.server REST (--serve)
storage/
  history.py       one JSON file per conversation
  doc_store.py     JSON document catalog (not wired into the TUI)
evaluation/        file-level Recall/Precision/MRR + keyword coverage over 10 queries
tests/             43 tests (pytest), all passing in 56 s
```

About 5,850 lines of Python. Data: 3 PDFs (57 pages, 115 chunks).

## 2. Features that work today

- Hybrid retrieval (FAISS dense + BM25 sparse) with weighted RRF and an EnsembleRetriever path.
- LangGraph corrective loop: heuristic relevance fast path, LLM yes/no grading, anchored query rewrite with cycle prevention.
- Streaming answers in the TUI, Groq and OpenRouter clients with retry/backoff, extractive fallback.
- Conversation persistence (JSON), session list/load/rename/delete, `/weight`, `/topk`, `/mode`, `/telemetry`.
- Diagnostics (`--check`), REST API (`--serve`), a small evaluation harness.

## 3. Problems found (verified by reading code and running it)

| # | Area | Problem | Impact |
|---|------|---------|--------|
| P1 | LLM | Default `GROQ_MODEL` in code is `llama-3.3-70b-versatile`, which Groq no longer serves; `.env` OpenRouter model `meta-llama/llama-3.3-70b-instruct:free` is gone from the free list | Fallback path fails at runtime |
| P2 | LLM | Provider fallback is silent; the answer never says which provider produced it; the extractive fallback is presented like a model answer | Violates "never pretend the original provider answered" |
| P3 | LLM | Grader returns "yes" on any LLM failure | Irrelevant context accepted silently |
| P4 | LLM | A stream that fails half way yields partial text and then the fallback answer appended | Garbled answers |
| P5 | Prompt | No citation format, no no-answer rule, no uncertainty rule | Unverifiable answers, hallucinations on out-of-scope questions |
| P6 | TUI | Graph mode fakes timing: retrieval = 25% of total, generation = 75% | Fake metrics |
| P7 | Memory | Conversation history is stored but never sent to the model | Follow-ups ("what about its disadvantages?") fail |
| P8 | Retrieval | Dedup key is `source::chunk_index`, but `chunk_index` restarts on every page | Different chunks collide and are dropped |
| P9 | Retrieval | BM25 tokenizer is `str.split()`: no lowercasing, punctuation kept (`"TCP,"` != `"tcp"`) | Keyword recall loss |
| P10 | Retrieval | RRF fetches only `top_k` from each retriever, no candidate pool, no reranker | Fusion can only reorder 4+4 docs; measured keyword coverage drops from 80% (dense) to 67% (hybrid) |
| P11 | Index | Any file change triggers a full rebuild; no per-document fingerprint; no deletion from the index | Slow, cannot remove a document safely |
| P12 | Index | FAISS uses L2 on normalized vectors, chunk cache is a pickle, writes are not atomic | Fragile on interruption, pickle is unsafe to load |
| P13 | Storage | Conversation JSON rewritten in place on every message, not atomic | Crash mid-write corrupts history |
| P14 | Loaders | No `.md` support | Requirement gap |
| P15 | Config | `AppConfig` unvalidated, read at import; env read again ad hoc in every module | Inconsistent settings |
| P16 | Code | `logging.basicConfig` repeated in many modules; duplicated source-summary code in `core/engine.py`; unused imports; Streamlit leftovers (`save_uploaded_files`, `streamlit` in requirements and pyproject) | Tech debt, conflicts with TUI-only rule |
| P17 | Eval | Metrics are file-level only; with 3 documents Recall@1 is saturated at 100% | Cannot measure retrieval changes |
| P18 | State | No cancellation, no session recovery, no stage events from the backend; the TUI owns business logic | Hard to test, no honest progress display |

## 4. Performance bottlenecks (measured)

- Cold start to first query: about 22 s (torch import + embedding model load + FAISS load).
- Full re-embed on any change: every chunk re-encoded even if one file changed.
- Retrieval itself is fast: dense 25 ms, BM25 2.6 ms, hybrid 13.6 ms (115 chunks, GPU).
- LLM latency dominates answer time (see `EVALUATION.md` for provider numbers).

## 5. Retrieval accuracy limitations

Baseline (file-level, top_k=5, 10 queries):

| Method | Recall@1 | MRR | Keyword coverage | Latency |
|--------|---------:|----:|-----------------:|--------:|
| Dense  | 100% | 1.000 | 80.3% | 25 ms |
| BM25   | 90%  | 0.933 | 72.3% | 2.6 ms |
| Hybrid RRF | 100% | 1.000 | 66.7% | 13.6 ms |

File-level metrics cannot separate methods on this corpus. Keyword coverage (a proxy for "the right chunk was retrieved") shows the current fusion is worse than dense alone, caused by P8, P9 and P10.

## 6. Technical debt

Streamlit leftovers, two parallel orchestration paths (`core/engine.py` and `ui/tui.py`), module-level singletons for LLM clients, env reads scattered across modules, pickle persistence, no type-checked config, string matching to detect transient errors.

## 7. Prioritized roadmap (implemented in this order)

1. **Correctness first**: stable chunk ids (P8), proper BM25 tokenizer (P9), candidate pool + reranker (P10), citations and no-answer path (P5), honest provider reporting (P1, P2, P4), remove fake timing (P6).
2. **Evaluation**: chunk-level gold labels, Precision/Recall@K, MRR, NDCG, answer metrics, before/after numbers (P17).
3. **Storage and state**: SQLite (WAL) for conversations, messages, memories, documents, chunks and embedding cache; atomic index writes; incremental indexing by fingerprint; safe deletion (P11, P12, P13).
4. **Memory**: conversation-scoped short-term window, summaries labelled as model-generated, history retrieval, long-term notes, follow-up resolution (P7).
5. **Engine**: one `RAGEngine` service emitting real stage events, cancellation, the TUI only renders (P18).
6. **Providers**: OpenAI-compatible provider layer, per-role models, explicit fallback reporting, Retry-After handling (P1 to P4).
7. **TUI**: Textual app with header, chat, thinking panel driven by real stages, input history and suggestions, status bar, themes.
8. **Docs and cleanup**: remove Streamlit, add `.md` loader (P14), validated config (P15), docs that match the code.
