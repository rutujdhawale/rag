# Architecture

Hybrid RAG is a terminal research assistant. One service, `RAGEngine`, owns all the logic; the Textual TUI, the one-shot CLI and the local JSON API are thin front ends over it.

```
main.py ──┬── ui/app.py (Textual TUI) ── ui/commands.py (slash commands)
          ├── -q / --check / --rebuild (Rich output)
          ├── --serve ── core/api.py (http.server, 127.0.0.1)
          └── --classic ── ui/tui.py ── core/engine.py ── pipeline/*   (original v1 shell, separate index)
                 │
                 ▼
        core/rag_engine.py  RAGEngine
          ├── core/index.py       HybridIndex: loaders, chunking, embeddings, FAISS + BM25, incremental sync
          ├── core/query.py       QueryAnalyzer: follow-up rewrite, decomposition, acronym expansion
          ├── core/retrieval.py   Retriever: candidate pools, fusion, dedup, rerank, diversity, context packing
          ├── core/answer.py      prompt, citation parsing and validation, not-found handling
          ├── core/providers.py   LLMClient: OpenAI-compatible providers, retries, explicit fallback, tool calls
          ├── core/websearch.py   Tavily client, source validation, dedup, relevance check, web_search tool
          ├── core/memory.py      ConversationStore + MemoryManager
          └── storage/db.py       SQLite (WAL), the single source of truth
```

Supporting modules: `core/config.py` (validated `Settings` from `.env`), `core/textutil.py` (tokenizer, token counting, hashing, shingles), `core/logging_setup.py` (JSON-lines log in `logs/`).

## One question, end to end

`RAGEngine.ask()` runs a fixed state machine. Each stage event is emitted when that step really starts, with its real timestamp; the TUI's thinking panel only renders these events, so there are no simulated progress bars.

1. **UNDERSTANDING QUERY.** Load the conversation's recent turns and build the memory context (below).
2. **REWRITING QUERY** (only when needed). Heuristics decide whether the question depends on earlier turns ("what about its disadvantages?"). Only then is the LLM asked for a standalone rewrite, so most questions cost no extra API call. The planner also splits comparisons into sub-queries and adds acronym expansions mined from the corpus ("UDP" to "User Datagram Protocol").
3. **SEARCHING KNOWLEDGE BASE / HYBRID RETRIEVAL.** For every planned query: FAISS dense search and BM25 search, `fetch_k` (20) candidates each, fused with reciprocal rank fusion (or min-max weighted fusion), near-duplicates removed by shingle Jaccard (0.85).
4. **RERANKING CONTEXT.** A cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores the top `rerank_pool` (10) candidates against the standalone question, caching each (query, chunk) score in a 4096-entry LRU so repeated and corrective searches skip pairs already scored; the final order blends the cross-encoder rank with the hybrid rank (`rerank_weight`, default 0.5). A per-source cap (3) keeps one document from crowding out the rest.
5. **ANALYZING EVIDENCE.** If the best cross-encoder score is below `WEAK_EVIDENCE_SCORE`, the engine asks for one corrective search query and retrieves again, keeping whichever result scored higher. If the best score is below `NO_ANSWER_SCORE`, it answers "not found" without calling the LLM. Otherwise chunks are packed into a token budget (3000) and weak chunks are dropped.
6. **SEARCHING THE WEB** (only with `TAVILY_API_KEY` and web search on). Relevance grading decides: if the best rerank score (the max over the packed chunks) is below `WEB_FALLBACK_SCORE` (-4), or the user asked with `/web <question>` / `--web` / `"web": true`, the standalone question is sent to Tavily. `core/websearch.check_results` then filters every result before the model sees it:
   - **source validation**: http(s) only, a public host (no IP address, `localhost`, `.local`, `.internal`), not on `WEB_SEARCH_BLOCKLIST`, at least 80 characters of text;
   - **deduplication**: by normalised URL (lowercase host, no `www`, fragment, tracking parameters or trailing slash) and by 5-word shingle Jaccard ≥ `dedup_threshold` against the other results and the document passages already in the context;
   - **relevance**: cross-encoder score against the question ≥ `WEB_MIN_RELEVANCE` (keyword overlap when reranking is off); survivors are sorted and capped at `WEB_SEARCH_MAX_RESULTS`.

   Kept results are appended as numbered sources with their URL. If the documents were unrelated (below `NO_ANSWER_SCORE`) they are dropped in favour of the web results; if nothing survived, the answer is "not found" without calling the model. The UI gets `web_search` and `web_results` events (kept, received, dropped by reason, time).
7. **GENERATING RESPONSE.** The prompt numbers sources `[1]..[n]` and requires a citation per claim and a "not found" reply when the sources don't contain the answer. Tokens stream to the UI. The generation call uses `REASONING_EFFORT` (default `low`) for gpt-oss models; helper roles always use `low`. Afterwards citations are parsed: unknown numbers are removed and flagged, then `repair_citations` runs (a citations-only line is joined to the line above; a claim citing several sources drops sources sharing under 20% of its content words and under half the best; an uncited claim of 4+ content words gets the one source holding at least 40% of them). Each valid number maps to one chunk (document, page, text), and a citation-support score is computed.
   With web search on, the model also gets a `web_search(query)` function tool (tool calls are assembled from the stream by index). Its results go through the same checks and come back in a `tool` message; the fallback search and tool calls together are capped at `WEB_SEARCH_MAX_CALLS`, after which `tool_choice` is `none`.
8. **DONE.** The answer, its sources, per-stage timings, retrieval stats, provider, model and token counts are saved with the message.

At startup `warmup()` loads the embedder and reranker and also opens the LLM client and its connection (`prewarm`, one cheap models call with a 5 s timeout, errors ignored), so the first question doesn't pay about 1.3 s of client and TLS setup.

Cancellation (Esc) sets a `threading.Event` checked between stages and inside the streaming loop. A question that was in flight when the app died is recorded in `app_state` and reported on next start.

## Indexing

At startup `RAGEngine.start()` loads the saved index and calls `HybridIndex.pending_changes()`, a size and mtime scan with no hashing and no models. Only when a file was added, changed or removed (or the chunking signature changed, or the last indexing was interrupted) does it run the full sync below; otherwise the app opens straight away and the UI never shows "indexing".

`HybridIndex.sync()` compares the data folder against the `documents` table:

- every file is fingerprinted with SHA-256; unchanged files are skipped,
- changed files are re-chunked, and only chunk texts not already in the `embeddings` cache are embedded,
- deleted files have their chunks and vectors removed,
- a file with the same hash as an indexed one is reported as a duplicate and skipped,
- a file that fails to load is recorded with its error and shown in `/documents failed`; the rest still index.

Loaders: PDF (PyMuPDF, falling back to pypdf), TXT, Markdown, DOCX, CSV and XLSX (each row becomes a `header: value; ...` line; one page per sheet). Chunking is recursive character splitting, 1000 characters with 150 overlap, keeping page numbers.

FAISS (`IndexFlatIP` over L2-normalised vectors, so scores are cosine similarity) and BM25 are derived from SQLite. FAISS is written atomically with a manifest; if the manifest doesn't match the chunks in SQLite (for example after an interrupted run), it is rebuilt from cached vectors without re-embedding. BM25 uses a lowercase, punctuation-stripping, stop-word-aware tokenizer and is rebuilt in memory. Changing chunk settings or the text pipeline version re-chunks everything automatically.

## Memory

Every query is scoped to one conversation id, so nothing leaks between conversations.

| Layer | What it is | How it is used |
|---|---|---|
| Short-term | The latest turns of this conversation | Packed newest-first into `SHORT_TERM_TOKEN_BUDGET` |
| Session summary | Model-written summary of older turns, made after `SUMMARIZE_AFTER_MESSAGES` | Sent labelled as "model-generated, may be imperfect", never as evidence |
| History | Older messages of the same conversation | BM25-retrieved by relevance to the question (`HISTORY_RETRIEVAL_K`), not sent wholesale |
| Long-term notes | Notes you add with `/memory add` (global, or `--here` for this conversation) | Included as user-authored notes |
| Documents | Which documents this conversation already cited | Listed in the memory context, which helps follow-ups |

Memory is context for understanding the question. Only retrieved document chunks count as sources and can be cited.

## Providers

`LLMClient` talks to Groq, OpenRouter, Cerebras and Gemini through the official `openai` SDK pointed at each provider's OpenAI-compatible endpoint. Models are configurable per role (generation, rewrite, decomposition, grading, summarization).

- Rate limits, timeouts and 5xx are retried with exponential backoff and jitter, honouring `Retry-After`.
- Auth, bad-request and not-found errors are not retried on the same provider.
- Fallback to the next provider in `LLM_PROVIDER_ORDER` is explicit: the answer footer names the provider and model that produced the text, and says when a fallback happened and why. A stream that fails half way emits a `reset` event first, so partial text from one provider is never merged with another's.
- With no key, or when every provider fails, the answer is the most relevant passages, clearly labelled as extractive.

## Storage

`storage/hybrid_rag.db` (SQLite, WAL mode). All writes go through `Database.transaction()`, so they are atomic.

| Table | Contents |
|---|---|
| `conversations` | id, title, timestamps |
| `messages` | role, content, and a JSON `meta` with sources, timings, provider and tokens |
| `summaries` | session summaries and which message they cover |
| `memories` | long-term notes (global or per conversation) |
| `documents` | path, hash, status, error, page and chunk counts |
| `chunks` | chunk id, document, page, ordinal, text |
| `embeddings` | vector cache keyed by model and text hash |
| `app_state` | theme, input history, settings overrides, in-flight query |

FAISS files live in `faiss_index/v2/`. The classic shell keeps its own index in `faiss_index/` and its conversations in `storage/conversations/`; the two never share state.

## Terminal UI

`ui/app.py` is a Textual app: header (conversation, document and chunk counts, provider), the chat log, a thinking panel driven by the engine's stage events (spinner, current stage and elapsed time, a timeline marking each stage done with its measured duration, skipped or pending, and live retrieval stats), the prompt with history (Up/Down) and command suggestions, and a status bar.

Work runs in worker threads; the engine reports back through `call_from_thread`, so the UI never blocks. Themes (`dark`, `teal`, `light`) are Textual themes; the choice is saved in `app_state`.

Interaction: the chat log scrolls with the mouse wheel, PgUp/PgDn and Ctrl+Home/Ctrl+End. Scrolling up while an answer streams keeps your position and shows a "new output below" jump bar. Long conversations load 40 messages at a time ("load earlier" at the top). Clicking a source expands its full text; clicking one of your own messages puts it back in the prompt to edit and resend. Ctrl+Y or `/copy` copies the last answer. Ctrl+C twice within 2 seconds quits (the first press also cancels a running answer); Ctrl+Q quits at once.

Loaders are light: the spinner, sweep bar and elapsed time repaint only their own line about 12 times a second, and the timeline and stats are redrawn only when their text changes. While indexing, the panel shows just the spinner dots and the real file count.

`ui/commands.py` parses and runs slash commands against the engine and returns renderables, so commands are unit-tested without a terminal.

## The classic shell

`python main.py --classic` runs the original v1 Rich shell unchanged: `ui/tui.py` over `core/engine.py` and the LangChain / LangGraph pipeline in `pipeline/`. It is kept for people who prefer its look and its graph mode; it doesn't get the fixes above. `python -m evaluation.run_eval retrieval --legacy` benchmarks it next to the new engine.

## Tests

`tests/` (pytest) covers the new engine with small fakes (`tests/fakes.py`: deterministic embedder, scripted LLM), so the suite needs no network and no model downloads for those tests: indexing and sync, retrieval and fusion, the query planner, citation parsing, memory scoping, provider retry and fallback, the engine state machine, the slash commands, and the Textual app via `run_test()`. The legacy pipeline's original tests are kept alongside.
