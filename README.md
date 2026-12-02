# Hybrid RAG

A terminal research assistant that answers questions from your own documents, with a citation on every claim. It combines semantic search (FAISS) and keyword search (BM25), reranks the results with a cross-encoder, and streams the answer from an LLM in a full-screen terminal UI that shows every step as it happens.

<p align="center">
  <img src="assets/tui-answer.svg" alt="An answer with citations, provider, timing and sources in the terminal UI" width="100%">
</p>

> **New here?** [`docs/hybrid-rag-explained.pdf`](docs/hybrid-rag-explained.pdf) explains the whole project from scratch: what RAG is, block diagrams, the indexing and question flows, every formula and threshold, worked examples with real numbers, the UI, evaluation and configuration (32 pages).

## Features

- **Hybrid retrieval**: dense (all-MiniLM-L6-v2 + FAISS) and sparse (BM25) search, merged with reciprocal rank fusion.
- **Reranking**: a cross-encoder (ms-marco-MiniLM-L-6-v2) re-scores the top 10 candidates, blended with the hybrid rank.
- **Query understanding**: follow-ups ("what about its disadvantages?") are rewritten into standalone questions, comparisons are split into sub-queries, and acronyms are expanded using definitions found in your own documents.
- **Evidence gates**: weak results trigger one corrective search; unrelated results return "not found" without calling the LLM.
- **Web search fallback (optional, Tavily)**: when the documents are too weak to answer, the question is searched on the web. Every web result is validated (real public URL, not blocklisted), deduplicated against other results and your passages, and scored by the same cross-encoder before the model sees it. Kept results are cited like documents, with the URL as the source. The model can also call a `web_search` tool for current information.
- **Verified citations**: every `[n]` is checked against the passages actually sent; invalid ones are removed. Each answer shows a citation-support score.
- **Incremental indexing**: startup does a quick size/mtime check and indexes only when a file was added, changed or removed; embeddings are cached by content hash; FAISS is written atomically and repaired from the cache if needed.
- **Formats**: PDF, DOCX, TXT, Markdown, CSV and XLSX.
- **Four LLM providers** (Groq, OpenRouter, Cerebras, Gemini) with retries, backoff and explicit fallback. The answer always names the provider and model that wrote it.
- **Conversation memory** in SQLite: recent turns, rolling summaries, relevant history and notes, scoped per conversation. Memory helps interpret questions but is never cited.
- **Streaming everywhere**: the TUI renders tokens as they arrive, `-q` prints them live, and the API streams Server-Sent Events with `"stream": true`.
- **Terminal UI** (Textual): live thinking panel with real stage timings (including "Searching the web" with kept/dropped counts), streaming Markdown, collapsible sources, scrolling, three themes, slash commands.
- **Also**: a one-shot CLI, a local JSON API, and the original v1 shell behind `--classic`.

## Screenshots

| Thinking (real stages and timings) | Sources expanded |
|---|---|
| <img src="assets/tui-thinking.svg" alt="Thinking panel"> | <img src="assets/tui-sources.svg" alt="Sources expanded"> |
| **Teal theme** (`F2` or `/theme teal`) | **`/documents` in the light theme** |
| <img src="assets/tui-answer-teal.svg" alt="Teal theme"> | <img src="assets/tui-documents-light.svg" alt="Documents in the light theme"> |

Screenshots use the three sample PDFs in `eval_data/` and are regenerated with `python scripts/screenshots.py`.

## Quick start

Requires Python 3.11 or newer.

```bash
git clone <repo-url> hybrid-rag
cd hybrid-rag
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
copy .env.example .env              # cp on macOS / Linux, then add at least one API key
```

Put your documents in `./data`, then:

```bash
python main.py
```

The first run downloads the embedder and the cross-encoder once (both small, CPU is fine); after that they load offline. Without an API key the app still runs, but answers are the best passages quoted verbatim, clearly labelled.

## How it works

```
               ┌──────────── indexing (startup, /documents sync) ────────────┐
 ./data ──► load ──► clean ──► chunk 1000/150 ──► embed (cached) ──► SQLite ──► FAISS + BM25

 question ──► understand ──► rewrite? ──► plan (sub-queries, acronyms)
          ──► dense + BM25 (20 each) ──► RRF fusion ──► dedup ──► rerank top 10 ──► diversify
          ──► evidence gate (weak: corrective search · unrelated: not found)
          ──► still weak and web on? ──► Tavily ──► validate ──► dedup ──► relevance check
          ──► pack 3000 tokens ──► LLM (stream, retry, fallback, web_search tool) ──► verify citations ──► answer
```

1. **Indexing**: at startup a size/mtime scan decides whether anything changed; if not, the saved index is loaded and no indexing runs. Files are fingerprinted (size and mtime, then SHA-256) so unchanged files cost nothing. Text is cleaned (NFKC, de-hyphenated), split into 1000-character chunks with 150 overlap, and embedded; vectors are cached in SQLite by text hash. FAISS (exact inner product) and BM25 are rebuilt from SQLite, which is the source of truth.
2. **Understanding**: follow-up questions are detected by pronouns, leading phrases and length, and rewritten with the last 4 turns. Comparisons ("A vs B") become extra sub-queries; acronyms defined in your documents add an expanded variant.
3. **Retrieval**: each query variant runs dense and BM25 search; lists are fused with RRF (`0.6/(60+rank) + 0.4/(60+rank)`), variants are merged with RRF, near-duplicates (5-word shingle Jaccard ≥ 0.85) are dropped, the cross-encoder reranks the top 10 (scores cached per query and chunk) and its rank is blended 50/50 with the hybrid rank, and at most 3 chunks per document are kept.
4. **Evidence**: a top rerank score below -2 triggers one corrective search with an LLM-written alternative query; below -9 the answer is "not found" with no LLM call.
5. **Web fallback** (with `TAVILY_API_KEY`): if the best rerank score is still below `WEB_FALLBACK_SCORE` (-4), the standalone question is searched on Tavily. Results must pass three checks: source validation (http(s), a real public host, not an IP or blocklisted domain, at least 80 characters of text), deduplication (normalised URL, or 5-word shingle Jaccard ≥ 0.85 against other results and the document passages) and relevance (cross-encoder score ≥ `WEB_MIN_RELEVANCE`). If the documents were unrelated and no web result survives, the answer is "not found" with no LLM call. The model also has a `web_search` tool whose results pass the same checks; fallback and tool calls together are capped at `WEB_SEARCH_MAX_CALLS`.
6. **Generation**: sources go into the prompt as numbered blocks under a 3000-token budget, with conversation context in a separate section marked "not a source". The answer streams in; citations are normalised, checked and mapped to document and page.
7. **Providers**: rate limits, timeouts and server errors are retried with backoff (honouring `Retry-After`); auth and bad-request errors move to the next provider. If every provider fails, you get an extractive answer.

The full explanation with diagrams, formulas and worked examples is in [`docs/hybrid-rag-explained.pdf`](docs/hybrid-rag-explained.pdf); the module-level design is in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Usage

```bash
python main.py                  # the TUI (syncs ./data first)
python main.py --no-sync        # the TUI without scanning ./data
python main.py -q "question"    # one answer, streamed as it is written, with sources
python main.py -q "question" --web        # search the web even if the documents answer
python main.py -q "question" --no-stream  # print only the finished answer
python main.py --check          # sync, then index, integrity and provider status
python main.py --rebuild        # re-chunk and re-index every document
python main.py --serve          # local JSON API on 127.0.0.1:8000
python main.py --classic        # the original v1 Rich shell
```

`-q` exits with 0 for a model answer, 2 for an extractive-only answer and 3 for a configuration error. The API offers `GET /health` and `POST /query` with `{"question": "..."}`; add `"stream": true` for Server-Sent Events (`stage`, `token`, `web_search`, `web_results`, then `done` with the full result) and `"web": true` to force a web search. It handles one question at a time and rejects bodies over 64 KB.

### Keys

| Key | Action |
|---|---|
| `Enter` / `Shift+Enter` | Send / new line |
| `Up` / `Down` | Input history |
| `Tab` | Complete a command |
| `Esc` | Cancel the running answer |
| `PgUp` / `PgDn`, `Ctrl+Home` / `Ctrl+End` | Scroll, jump to top / latest |
| `Ctrl+S` | Show or hide sources |
| `Ctrl+Y` | Copy the last answer |
| `F2` | Theme: dark → teal → light |
| `Ctrl+L` | Clear the screen |
| `Ctrl+C` twice / `Ctrl+Q` | Quit |

Click a source to expand it, click your own message to edit and resend it.

### Commands

| Command | What it does |
|---|---|
| `/help` | Commands and keys |
| `/new`, `/sessions`, `/switch`, `/rename`, `/delete` | Manage conversations |
| `/documents [sync \| check \| failed \| remove <file>]` | Index status, re-scan, integrity check, failures, removal |
| `/sources [n]` | Sources of the last answer, or the full text of one |
| `/memory [add [--here] \| delete \| clear \| export]` | View and manage memory |
| `/model [provider [model]]` | Providers, keys present, models; switch provider |
| `/web [on \| off \| <question>]` | Web search status, toggle it, or answer one question with a web search |
| `/settings [key value \| reset]` | Retrieval settings, saved across restarts |
| `/theme`, `/copy`, `/history`, `/clear`, `/export`, `/quit` | The rest |

Full reference: [`docs/commands.md`](docs/commands.md).

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)). API keys are read only from the environment and are never stored in the database, logs or exports.

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `CEREBRAS_API_KEY`, `GEMINI_API_KEY` | empty | At least one for model answers |
| `LLM_PROVIDER`, `LLM_PROVIDER_ORDER` | `groq`, `groq,openrouter,cerebras,gemini` | Primary provider and fallback order |
| `LLM_ALLOW_FALLBACK` | `true` | Switch provider on failure (always reported) |
| `GROQ_MODEL`, `OPENROUTER_MODEL`, `CEREBRAS_MODEL`, `GEMINI_MODEL` | see `.env.example` | Model per provider |
| `MODEL_GENERATION`, `MODEL_REWRITE`, … | empty | Optional model per role (`model` or `provider:model`) |
| `REASONING_EFFORT` | `low` | Answer reasoning effort for gpt-oss models: `low`, `medium` or `high` (helpers always use `low`) |
| `DATA_DIR` | `./data` | Documents folder |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1000`, `150` | Changing them re-chunks on next start |
| `FUSION_METHOD`, `RRF_K` | `rrf`, `60` | `rrf` or `weighted` |
| `SEMANTIC_WEIGHT`, `KEYWORD_WEIGHT` | `0.6`, `0.4` | Dense vs BM25 weight |
| `RETRIEVER_TOP_K`, `RETRIEVER_FETCH_K` | `5`, `20` | Final chunks, candidates per search |
| `ENABLE_RERANKER`, `RERANK_POOL`, `RERANK_WEIGHT` | `true`, `10`, `0.5` | Cross-encoder settings |
| `WEAK_EVIDENCE_SCORE`, `NO_ANSWER_SCORE` | `-2.0`, `-9.0` | Evidence gates |
| `TAVILY_API_KEY` | empty | Turns on the web search fallback |
| `WEB_SEARCH` | `true` | Default for web search when a key is set (`/web on\|off` overrides and is saved) |
| `WEB_FALLBACK_SCORE`, `WEB_MIN_RELEVANCE` | `-4.0`, `-4.0` | Search the web below this best document score; minimum cross-encoder score for a web result |
| `WEB_SEARCH_MAX_RESULTS`, `WEB_SEARCH_MAX_CALLS` | `5`, `2` | Results kept per search, searches per answer |
| `WEB_SEARCH_DEPTH`, `WEB_SEARCH_BLOCKLIST` | `basic`, social sites | Tavily depth; domains never used as sources |
| `CONTEXT_TOKEN_BUDGET` | `3000` | Tokens of sources per prompt |
| `TUI_THEME` | `dark` | `dark`, `teal` or `light` |

Invalid values stop startup with a clear message. Retrieval settings can also be changed live with `/settings`.

## Evaluation

Measured on the three sample PDFs in `eval_data/` (115 chunks) with 28 hand-labelled questions (24 answerable, 4 with no answer). Details and per-question results: [`EVALUATION.md`](EVALUATION.md) and `evaluation/results/`.

| Configuration | R@5 | R@1 | MRR | NDCG@5 | p50 latency |
|---|---|---|---|---|---|
| Original v1 pipeline | 0.750 | 0.458 | 0.622 | 0.644 | 8.2 ms |
| Hybrid RRF only | 0.958 | 0.771 | 0.896 | 0.901 | 14.7 ms |
| Full, no rerank | 1.000 | 0.854 | 0.972 | 0.970 | 22.3 ms |
| Full + rerank 0.5, pool 20 (old default) | 0.979 | 0.854 | 0.972 | 0.960 | 551 ms |
| **Full + rerank 0.5, pool 10 (default)** | 1.000 | 0.854 | 0.972 | 0.966 | 315 ms |

Answers (Groq `openai/gpt-oss-20b`): correctness 0.958, citation correctness 0.903, faithfulness 0.744, not-found accuracy 4/4, latency p50 1.01 s / p95 1.56 s (with a pause between questions so the free tier doesn't throttle). Citation gains come from a stricter prompt plus a deterministic repair step (see [`EVALUATION.md`](EVALUATION.md)). On this small set the reranker barely changes ranking by itself; it stays on because its scores drive the evidence gates. Turn it off with `/settings rerank false` for faster answers.

```bash
python -m evaluation.run_eval retrieval     # retrieval benchmark
python -m evaluation.run_eval answers       # end-to-end answers (needs an API key)
```

## Project structure

```
main.py              entry point
core/                engine: config, index, query, retrieval, answer, providers, memory, rag_engine, api
storage/db.py        SQLite layer (WAL)
ui/                  app.py (Textual TUI), commands.py (slash commands), tui.py (classic shell)
pipeline/            v1 LangChain / LangGraph pipeline (classic shell only)
evaluation/          gold dataset, metrics, benchmark runner, results
tests/               pytest suite with deterministic fakes
scripts/             screenshots.py, build_explainer.py
assets/              README screenshots
docs/                commands.md, hybrid-rag-explained.pdf, img/
data/                your documents (not committed)
```

## Classic mode

`python main.py --classic` runs the original v1 Rich shell, unchanged, with its own LangGraph pipeline and index in `faiss_index/`. It is kept for people who prefer its look.

<p align="center">
  <img src="assets/tui-demo.png" alt="The classic v1 shell" width="80%">
</p>

## Tests

```bash
pytest
```

178 tests. The engine is tested with a hash-based fake embedder and a scripted fake LLM, so those tests need no network, API key or model download. The Textual UI is tested headless with `run_test()`.

## Documentation

- [`docs/hybrid-rag-explained.pdf`](docs/hybrid-rag-explained.pdf): the project explained from scratch, with diagrams (rebuild with `python scripts/build_explainer.py`)
- [`ARCHITECTURE.md`](ARCHITECTURE.md): modules and design decisions
- [`EVALUATION.md`](EVALUATION.md): benchmark method and results
- [`docs/commands.md`](docs/commands.md): every command and key

## License

MIT.
