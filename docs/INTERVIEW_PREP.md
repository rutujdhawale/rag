# Hybrid RAG: Interview Prep

Everything you need to explain this project in a technical or PM interview: the pitch, a spoken walkthrough, every technical detail with the reason behind it, the real numbers, and the cross-questions interviewers ask, with answers.

All numbers here come from `EVALUATION.md` and `evaluation/results/`. Don't round them up in an interview: a precise, honest number with its caveat lands better than a big one.

For the reasoning behind every metric and every design choice (alternatives, trade-offs, "why not X?"), see `DESIGN_DECISIONS.md`.

---

## 1. The pitch

### 30 seconds

> "I built a terminal research assistant for my own studying, and to learn how LLMs can be made more trustworthy. It answers questions from your own documents, with a citation on every claim. It combines semantic search and keyword search, reranks with a cross-encoder, and refuses to answer when the documents don't contain the answer. I then audited my own first version, found 18 problems, and rebuilt it. Retrieval recall@5 went from 0.75 to 1.00 on a hand-labelled set, citation correctness went from 0.785 to 0.903, and median answer time is about 1 second on free LLM providers."

### 2 minutes (the version to say out loud)

> "The problem: LLMs make things up, and when you ask about your own notes or PDFs they either don't know them or hallucinate. RAG fixes that by retrieving the relevant passages first and making the model answer only from them.
>
> My first version worked, but when I audited it I found real bugs. Chunk ids collided so good chunks were silently dropped. The keyword search didn't lowercase or strip punctuation, so 'TCP,' didn't match 'tcp'. Follow-up questions like 'what about its disadvantages?' failed because history was never sent. And provider fallback was silent, so you never knew which model wrote an answer.
>
> So I rebuilt it around one engine with a fixed pipeline. Documents are fingerprinted, chunked and embedded once, with SQLite as the source of truth and FAISS plus BM25 built from it. At question time I first understand the query: rewrite follow-ups, split comparisons into sub-queries, and expand acronyms using definitions mined from the documents themselves. Then dense and keyword search each return 20 candidates, I fuse them with reciprocal rank fusion, remove near-duplicates, and a cross-encoder reranks the top 10.
>
> The reranker score also acts as an evidence gate: weak evidence triggers one corrective search, and if nothing relevant exists the system says 'not found' without even calling the LLM. The model must cite a numbered source on every claim, and afterwards I verify each citation deterministically, removing invalid ones and repairing misplaced ones.
>
> To know whether any of this helped, I built a 28-question hand-labelled benchmark, including follow-ups and questions with no answer. Recall@5 went from 0.75 to 1.00, follow-up recall from 0.33 to 1.00, all 4 no-answer questions are refused, and citation correctness is 0.903. It's covered by 151 tests that run offline with fake embedders and a scripted LLM."

### One line per audience

- **Engineer:** "Hybrid dense + BM25 retrieval with RRF, cross-encoder rerank, evidence gates and deterministic citation verification, measured on a labelled benchmark."
- **PM / non-technical:** "A document Q&A tool that shows its sources for every sentence and says 'I don't know' instead of guessing."

---

## 1b. Why I built it (say this early, it frames everything)

> "I built this for myself. I study from a lot of PDFs, notes and slides, and when I asked a chatbot about them it either didn't know my material or confidently made things up. I wanted a tool I could actually trust for my own studying.
>
> But the bigger reason was to understand how LLMs can be made better without training them. A model on its own guesses. I wanted to learn, hands-on, which techniques actually fix that: giving it the right context (retrieval), forcing it to show where each claim came from (citations), letting it say 'I don't know' (evidence gates), and keeping it reliable when a provider fails. And most importantly, how to *measure* whether each of those helped, instead of assuming."

**What it taught me about making LLMs better** (good to say when asked "what did you learn?"):

1. **Most of the quality comes from what you feed the model, not the model.** Fixing retrieval bugs (chunk ids, the tokenizer, the candidate pool) took recall@5 from 0.75 to 0.958 before any new model or prompt trick.
2. **Grounding beats bigger models for factual questions.** A small free model (gpt-oss-20b) with good retrieval and strict rules got 0.958 correctness on my set.
3. **Hallucination is reduced by design, not hope.** Two layers: don't call the model when evidence is missing, and make it say NOT_FOUND when the sources don't answer. 4/4 no-answer questions refused.
4. **Prompts set behaviour, but code must check it.** The prompt asks for citations; deterministic verification removes fake ones and repairs misplaced ones. Citation correctness 0.785 → 0.903.
5. **"More components" isn't "better".** The cross-encoder didn't improve ranking here. Only measuring showed that.
6. **Reasoning effort is a cost dial.** Low reasoning halved completion tokens (279 → 138) with no correctness loss.
7. **Reliability is part of quality.** Free providers rate-limit and retire models; retries, fallback and honest reporting keep answers coming.
8. **You can't improve what you don't measure.** Building the labelled benchmark was the turning point of the project.

---

## 1c. "How do you measure success?" (the full answer)

Answer in three layers: did it work for me, is the system good (measured), and what I'd track if it had users.

> "I measure it at three levels. First, the goal I built it for: can I ask questions about my own documents and trust the answer? For that I built a 28-question hand-labelled benchmark covering simple, multi-step, multi-document, ambiguous, follow-up and no-answer questions. Second, the system metrics on that benchmark: retrieval quality, answer quality and speed, each compared against my first version. Third, if real users had it, product metrics like how often people open sources, thumbs-down rate and retention."

### Layer 1: Retrieval quality (did we find the right passages?)

| Metric | What it means | v1 | Now |
|---|---|---:|---:|
| Recall@5 | Share of the needed evidence found in the top 5 chunks | 0.750 | **1.000** |
| Recall@1 | Needed evidence in the very first chunk | 0.458 | **0.854** |
| MRR | 1 / rank of the first relevant chunk, averaged | 0.622 | **0.972** |
| NDCG@5 | Ranking quality, weighted by position | 0.644 | **0.966** |
| Follow-up recall@5 | Same, only on follow-up questions | 0.33 | **1.00** |

### Layer 2: Answer quality (is the answer right and honest?)

| Metric | What it means | Result |
|---|---|---:|
| Correctness | Expected keywords present in the answer (a proxy) | 0.958 |
| Citation correctness | Share of cited chunks that are actually relevant | 0.785 → **0.903** |
| Faithfulness | Word overlap between each cited sentence and its source (a proxy) | 0.576 → **0.744** |
| Not-found accuracy | Unanswerable questions correctly refused | **4/4** |
| False not-found | Answerable questions wrongly refused | **0** |
| Errors | Questions that failed | 0 |

### Layer 3: Speed, cost and reliability

| Metric | Result |
|---|---:|
| Answer latency p50 / p95 | 1.01 s / 1.56 s |
| vs old settings, same pacing | about 26% faster at p50, 24% at p95 |
| Retrieval-only latency | ~315 ms (with rerank), ~22 ms without |
| Avg tokens per answer (prompt / completion) | 857 / 138 |
| Provider fallbacks in the run | 0 |
| Cold start | ~22 s → 14.2 s |
| Tests | 151, offline |

### Layer 4: If it had real users (what I'd add)

| Goal | Metric |
|---|---|
| Trust (north star) | Share of answers where the user opened a source or didn't flag it |
| Quality | Thumbs-down rate, reported wrong answers, false not-found reports, weekly sampled citation check |
| Reliability | p95 latency, error rate, provider fallback rate |
| Engagement | Questions per session, documents indexed per user, 4-week retention |
| Cost | Tokens and cost per answered question |

### Guardrails on the metrics (say this, it shows maturity)

- The set is small: one question moves recall@5 by about 0.04, so smaller differences are noise.
- I wrote and labelled the questions myself, and tuned thresholds on the same set. There's no held-out test set yet.
- Correctness and faithfulness are cheap lexical proxies, not human or LLM judgements.
- Every run is saved to `evaluation/results/`, so any change is compared against the last run, and a real drop blocks it.

### Short version (if they want 20 seconds)

> "For me, success was trusting answers on my own documents. I measured that with a 28-question labelled benchmark: recall@5 went from 0.75 to 1.00, citation correctness from 0.785 to 0.903, all 4 unanswerable questions were refused with zero false refusals, and median answers take about a second. If it had users, I'd track source opens, thumbs-down rate, latency and retention."

---

## 2. Tech stack

| Layer | Choice | Why this one |
|---|---|---|
| Language | Python 3.11+ | ML ecosystem, sentence-transformers, FAISS |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dims) | Small, fast on CPU, good general quality; free and local |
| Vector index | FAISS `IndexFlatIP` on L2-normalised vectors | Exact search (= cosine similarity); at ~100s to low 1000s of chunks, exact is fast enough and has no recall loss |
| Keyword search | `rank-bm25` with a custom tokenizer | Catches exact terms (port numbers, acronyms, names) that embeddings blur |
| Fusion | Weighted Reciprocal Rank Fusion, k=60 | Works on ranks, so no need to calibrate cosine vs BM25 scores |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reads query and passage together, much better relevance signal; its score also drives the evidence gates |
| Chunking | Recursive character splitter, 1000 chars, 150 overlap | Keeps paragraphs together; overlap so a fact on a boundary isn't lost |
| Token counting | `tiktoken` cl100k (falls back to chars/4) | Packing context into a token budget |
| LLMs | Groq, OpenRouter, Cerebras, Gemini via the `openai` SDK | All expose OpenAI-compatible endpoints, so one client handles four providers. Default: Groq `openai/gpt-oss-20b` |
| Storage | SQLite in WAL mode | Single file, transactional, no server; source of truth for documents, chunks, embeddings cache, conversations, memory |
| UI | Textual (full-screen TUI) + Rich | Real terminal app with async workers, themes, headless testing |
| Loaders | PyMuPDF (pypdf fallback), python-docx, openpyxl/pandas | PDF, DOCX, TXT, MD, CSV, XLSX |
| Tests | pytest, 151 tests | Deterministic fakes, no network needed for engine tests |

---

## 3. Architecture

```
main.py ──┬── ui/app.py  (Textual TUI) ── ui/commands.py (slash commands)
          ├── -q / --check / --rebuild  (one-shot CLI)
          ├── --serve ── core/api.py   (local JSON API, 127.0.0.1:8000)
          └── --classic ── original v1 LangChain/LangGraph shell (kept, separate index)
                 │
                 ▼
        core/rag_engine.py  RAGEngine   (all logic lives here; front ends only render)
          ├── core/index.py       HybridIndex: loaders, chunking, embeddings, FAISS + BM25, incremental sync
          ├── core/query.py       QueryAnalyzer: follow-up rewrite, decomposition, acronym expansion
          ├── core/retrieval.py   Retriever: candidates, fusion, dedup, rerank, diversity, context packing
          ├── core/answer.py      prompt, citation parsing, verification and repair, not-found
          ├── core/providers.py   LLMClient: 4 providers, retries, explicit fallback
          ├── core/memory.py      conversations + layered memory
          └── storage/db.py       SQLite (WAL), single source of truth
```

**Design principle to mention:** one engine, thin front ends. The TUI, CLI and API all call `RAGEngine.ask()`. The engine emits real stage events (with real timestamps), and the UI only renders them. That made the engine testable without a terminal and removed the fake progress timings v1 had.

### Indexing flow

```
./data ─► fingerprint (size+mtime, then SHA-256) ─► unchanged? skip
       ─► load pages ─► clean (NFKC, de-hyphenate) ─► chunk 1000/150 (keeps page numbers)
       ─► embed only texts not already in the cache (keyed by model + text hash)
       ─► write to SQLite ─► rebuild FAISS (atomic write + manifest) and BM25 in memory
```

### Question flow (the state machine in `RAGEngine._ask`)

```
UNDERSTANDING QUERY  ─► load recent turns + memory context
REWRITING QUERY      ─► only if heuristics say it's a follow-up (LLM call)
                        + decomposition ("A vs B" → A, B) + acronym expansion
SEARCHING            ─► per query variant: dense top 20 + BM25 top 20
HYBRID RETRIEVAL     ─► RRF per variant, then RRF across variants, near-dup removal
RERANKING CONTEXT    ─► cross-encoder on top 10, blended 50/50 with hybrid rank, max 3 chunks per doc
ANALYZING EVIDENCE   ─► top score < -2: one corrective search; < -9: "not found", no LLM call
                        pack chunks into 3000 tokens, drop weak ones
GENERATING RESPONSE  ─► numbered sources, stream tokens, retry / fallback
                        ─► parse, verify and repair citations ─► citation-support score
DONE                 ─► save answer + sources + timings + provider + tokens
```

---

## 4. Component deep dives (what, how, why)

### 4.1 Indexing

- **Incremental sync.** Each file is fingerprinted. Unchanged files cost nothing; changed files are re-chunked; only chunk texts not already in the embedding cache are embedded; deleted files have their chunks and vectors removed. Same-hash duplicates are skipped and reported. A file that fails to load is recorded with its error and the rest still index.
- **SQLite is the source of truth; FAISS is derived.** FAISS is written atomically with a manifest. If the manifest doesn't match SQLite (say the app was killed mid-write), FAISS is rebuilt from cached vectors without re-embedding.
- **Why not pickle?** v1 used a pickled docstore: unsafe to load and fragile. SQLite gives transactions and crash safety.
- **Stable chunk ids.** v1 keyed chunks as `source::chunk_index`, but the index restarted on every page, so different chunks collided and were dropped during dedup. Now ids include document, page and ordinal.
- **Settings-aware.** Changing chunk size/overlap or the text pipeline version re-chunks everything automatically.

### 4.2 Query understanding (`core/query.py`)

- **Follow-up detection is heuristic first, LLM second.** A question is treated as a follow-up only if there is history and it starts with phrases like "what about", "and", "tell me more", contains a pronoun (it, its, they, this, those...), or has 2 or fewer content words ("advantages?"). Only then is the LLM asked for a standalone rewrite. Most questions cost zero extra API calls.
- **Decomposition.** Regexes catch "difference between A and B", "compare A with B", "A vs B", and multi-question messages. Each part becomes its own search query.
- **Acronym expansion mined from the corpus.** Patterns like "User Datagram Protocol (UDP)" or "UDP (User Datagram Protocol)" are mined from the documents, with a check that the initials spell the acronym. A question mentioning "UDP" gets an extra query with the long form. No hand-written dictionary, and it adapts to whatever documents you load.
- **Impact:** follow-up recall@5 went from 0.33 (v1) to 1.00.

### 4.3 Retrieval (`core/retrieval.py`)

**Why hybrid?** Dense search understands meaning ("how do devices find each other's MAC address" finds ARP) but blurs exact tokens. BM25 nails exact terms (port 443, "802.11", rare names) but misses paraphrases. On the benchmark, BM25 alone (R@5 0.896) actually beat dense alone (0.854), and fusing them beat both (0.958).

**BM25 tokenizer.** Lowercases, splits on non-alphanumerics but keeps tokens like `ipv4`, `802.11`, `c++`, and drops stop words. v1 used `str.split()`, so "TCP," never matched "tcp".

**Candidate pool.** Each retriever returns `fetch_k = 20` candidates and we keep `top_k = 5`. v1 fetched only top_k from each, so fusion could only reorder 4+4 docs.

**Reciprocal Rank Fusion:**

```
score(chunk) = Σ  w_i / (k + rank_i)      k = 60, w_dense = 0.6, w_bm25 = 0.4
```

Worked example:
- Chunk A: dense rank 1, BM25 rank 3 → 0.6/61 + 0.4/63 = 0.00984 + 0.00635 = **0.01619**
- Chunk B: dense rank 2 only → 0.6/62 = **0.00968**
- Chunk C: BM25 rank 1 only → 0.4/61 = **0.00656**

Being found by both retrievers matters more than being first in one. That's the point.

**Why RRF over score fusion?** Cosine scores (0 to 1) and BM25 scores (unbounded) aren't comparable. RRF only uses ranks, so no calibration. A min-max weighted fusion is also implemented (`FUSION_METHOD=weighted`); it scored slightly lower (R@5 0.938 vs 0.958).

**Multi-query merge.** Each query variant (original, sub-queries, acronym expansion, corrective rewrite) is fused separately, then the variant lists are merged with RRF again (equal weights).

**Near-duplicate removal.** 5-word shingles, Jaccard similarity ≥ 0.85 → drop. Overlapping chunks and repeated slides otherwise waste context slots.

**Reranking.** The cross-encoder scores the top 10 (`RERANK_POOL`) against the standalone question. Its rank is blended with the hybrid rank:

```
final(i) = 0.5 / (60 + rerank_rank_i) + 0.5 / (60 + hybrid_rank_i)
```

Scores are cached per (query, chunk) in a 4096-entry LRU, so corrective searches don't re-score the same pairs.

**Diversity.** At most 3 chunks per document, back-filled if fewer than 5 remain. Stops one long PDF crowding out a second relevant document (matters for multi-document questions).

**Context packing.** Greedy by rank into a 3000-token budget. Chunks scoring below `max(-6, top - 10)` are dropped, but the best chunk is always kept.

### 4.4 Evidence gates (the hallucination defence)

The ms-marco cross-encoder outputs logits: relevant passages score above 0, unrelated ones below about -8.

| Top rerank score | Action |
|---|---|
| ≥ -2 | Answer normally |
| < -2 (`WEAK_EVIDENCE_SCORE`) | Ask the LLM for one alternative search query, retrieve again, keep whichever scored higher |
| < -9 (`NO_ANSWER_SCORE`) | Return "not found" **without calling the LLM** |

**How the thresholds were set (data, not guesses):** `run_eval thresholds` recorded the top score per question. The lowest answerable question scored -8.06. No-answer questions scored -9.81, -11.07, -11.26 and -1.34. So -9.0 sits below every answerable question and above three of four no-answer ones. The fourth (-1.34) shares vocabulary with the corpus; it reaches the model, and the prompt's NOT_FOUND rule catches it. Result: 4/4 no-answer questions refused, 0 false refusals.

**Two layers of defence:** a cheap deterministic gate first, then the prompt rule as backup.

### 4.5 Generation and citations (`core/answer.py`)

**Prompt layout:**
1. System rules: cite every factual sentence as `[n]`, cite only sources that directly state the fact, citation at the end of each bullet or in the last table cell, never on a separate line; use only the sources; if they don't answer, first line `NOT_FOUND`; partial answers say what's missing; conflicting sources cite both sides; conversation context is never a source.
2. User message sections: `## Conversation context (not a source, do not cite)`, `## Sources` as `[1] (file, page 3)` blocks, `## Question` (plus "Interpreted as: ..." when rewritten).

**After generation, deterministic checks (no extra LLM call):**
1. **Normalise:** gpt-oss sometimes cites as `【1】` or `【1†L3-L5】`; these are folded to `[1]`.
2. **Validate:** citation numbers that don't exist in the sources sent are removed and counted as invalid.
3. **Repair** (`repair_citations`):
   - A line holding only citations is joined to the line above.
   - A claim citing several sources drops any source sharing under 20% of the claim's content words **and** under half the best cited source.
   - An uncited claim with 4+ content words gets the one source holding at least 40% of its words.
   - Headers, code blocks and table header rows are never touched.
4. **Map:** each valid `[n]` → document, page and chunk text, shown in the UI and expandable.
5. **Score:** `citation_support` = for each cited sentence, the share of its content words found in the cited chunk, averaged. Shown with each answer.

**Impact:** citation correctness 0.785 → 0.903, faithfulness proxy 0.576 → 0.744 (prompt change and repair measured together).

### 4.6 Providers (`core/providers.py`)

- One `LLMClient`, four providers via OpenAI-compatible endpoints.
- **Per-role models:** generation, rewrite, decomposition, grading, summarization can each use a different model (`MODEL_REWRITE=groq:...`), so cheap helpers don't use the expensive model.
- **Error classification:** 429, timeouts, connection errors, 5xx → retry with exponential backoff + jitter, honouring `Retry-After`. Auth, permission, not-found, bad-request → don't retry, move to the next provider.
- **Explicit fallback:** the answer footer names the provider and model that actually wrote it, and says when and why a fallback happened.
- **No mixed streams:** if a stream fails halfway, a `reset` event is emitted first, so partial text from provider A is never glued to provider B's answer (a real v1 bug).
- **No key or every provider down:** the answer is the top passages quoted verbatim, clearly labelled "extractive". CLI exit code 2 signals that.
- **Prewarm:** at startup one cheap call opens the client and TLS connection, saving about 1.3 s on the first question.
- **`reasoning_effort=low`** for gpt-oss: halved completion tokens (279 → 138) with no correctness loss.

### 4.7 Memory (`core/memory.py`)

Every query is scoped to one conversation id, so nothing leaks between conversations.

| Layer | What | How it's used |
|---|---|---|
| Short-term | Latest turns | Packed newest-first into 1200 tokens |
| Session summary | Model-written summary after 12 messages | Labelled "model-generated, may be imperfect" |
| History | Older messages | BM25-retrieved by relevance (top 3), not sent wholesale |
| Long-term notes | `/memory add` (global or this conversation) | Included as user notes |
| Documents | Docs this conversation already cited | Helps follow-ups |

**Key rule:** memory helps interpret the question but is never citable. Only retrieved document chunks are evidence.

### 4.8 Storage

SQLite, WAL mode, every write inside `Database.transaction()`. Tables: `conversations`, `messages` (with JSON meta: sources, timings, provider, tokens), `summaries`, `memories`, `documents`, `chunks`, `embeddings` (cache keyed by model + text hash), `app_state` (theme, input history, settings overrides, in-flight query). An in-flight question is recorded, so after a crash the app reports it on next start.

### 4.9 Terminal UI

- Textual app: header, chat log, a **thinking panel driven by real engine events** (each stage with its measured duration, live retrieval stats), prompt with history and command suggestions, status bar.
- Work runs in worker threads; the engine reports back via `call_from_thread`, so the UI never blocks.
- **Esc cancels** a running answer: a `threading.Event` is checked between stages and inside the streaming loop.
- Click a source to expand it, click your own message to edit and resend, Ctrl+Y copies, F2 cycles dark/teal/light themes.
- Slash commands (`/documents`, `/sources`, `/memory`, `/model`, `/settings`...) return renderables, so they're unit-tested without a terminal.
- Settings like `rerank` or `top_k` can be changed live with `/settings` and persist.

### 4.10 Config and ops

- One validated `Settings` dataclass from `.env`. Invalid values (weights outside 0-1, overlap ≥ chunk size, fetch_k < top_k...) stop startup with a clear message.
- API keys only from the environment, never written to the database, logs or exports.
- JSON-lines logs in `logs/`.
- Local API: `GET /health`, `POST /query`, bound to 127.0.0.1, rejects bodies over 64 KB, one question at a time.

---

## 5. Numbers to remember

| What | Number |
|---|---|
| Benchmark | 28 hand-labelled questions (10 simple, 5 multi-step, 3 multi-doc, 3 ambiguous, 3 follow-up, 4 no-answer) over 3 PDFs, 115 chunks |
| Recall@5 | 0.750 (v1) → 1.000 |
| MRR | 0.622 → 0.972 |
| NDCG@5 | 0.644 → 0.966 |
| Follow-up recall@5 | 0.33 → 1.00 |
| Citation correctness | 0.785 → 0.903 |
| Faithfulness proxy | 0.576 → 0.744 |
| Answer correctness (keyword proxy) | 0.958 |
| No-answer questions refused | 4/4, with 0 false refusals |
| Answer latency (Groq gpt-oss-20b) | p50 1.01 s, p95 1.56 s |
| Speed-up vs old settings, same pacing | about 26% at p50, 24% at p95 |
| Retrieval-only latency | ~315 ms with rerank (pool 10), ~22 ms without |
| Rerank pool 20 → 10 | 551 ms → 315 ms, no metric lost |
| Cold start | ~22 s → 14.2 s; unchanged-index start + sync 0.1 s |
| Memory after warm-up | 577 MB |
| Tests | 151, offline |

---

## 6. The story (STAR format, for "tell me about a project")

- **Situation:** I had a working RAG chatbot, but I didn't trust it. Answers had no citations, follow-ups failed, and I had no way to measure retrieval quality.
- **Task:** Make it trustworthy enough to rely on: verifiable citations, honest "I don't know", and numbers that prove each change helped.
- **Action:**
  1. Audited my own code and wrote down 18 concrete problems with their impact (`PROJECT_AUDIT.md`). Some were silent bugs: colliding chunk ids, a tokenizer that didn't lowercase, history never sent to the model, silent provider fallback, fake progress timings.
  2. Built a chunk-level labelled benchmark first, because v1's file-level metrics were saturated at 100% and couldn't tell methods apart.
  3. Fixed correctness first (ids, tokenizer, candidate pool), then added the query planner, reranker, evidence gates, citation verification, SQLite storage and incremental indexing.
  4. Measured every change, including ones that didn't help.
- **Result:** R@5 0.75 → 1.00, MRR 0.62 → 0.97, citation correctness 0.785 → 0.903, all no-answer questions refused, ~1 s median answers on free providers, 151 tests.

**The honest finding that makes the story credible:** the cross-encoder **didn't improve ranking** on this corpus. Pure reranking was worse than none. I kept it on because its scores power the evidence gates, and I cut its pool from 20 to 10, which nearly halved its cost with no metric loss. Interviewers like this: you measured, you didn't just add components.

---

## 7. Technical interview questions

**Q: What is RAG and why use it instead of fine-tuning?**
Retrieve relevant passages at query time and make the model answer from them. Versus fine-tuning: documents can change without retraining, answers can cite sources, it's cheap, and the model can say "not in the documents". Fine-tuning teaches style or format well but is bad at memorising facts reliably and can't cite.

**Q: Why hybrid search? Isn't dense search enough?**
Not here. Dense alone R@5 0.854, BM25 alone 0.896, fused 0.958. Technical notes are full of exact tokens (protocol names, port numbers, acronyms) where BM25 is strong; dense handles paraphrases. They fail on different questions, which is exactly when fusion helps.

**Q: Why RRF and not a weighted sum of scores?**
Cosine similarity and BM25 scores live on different scales and BM25 isn't bounded. RRF uses ranks only, so no normalisation is needed and it's robust. I also implemented min-max weighted fusion; it scored 0.938 vs 0.958.

**Q: Why k = 60 in RRF?**
It's the standard value from the original RRF paper. It flattens the curve so rank 1 vs rank 2 isn't a huge jump, and items found by both retrievers win. I didn't tune it; with 24 questions, tuning it would be overfitting.

**Q: Why 0.6 / 0.4 weights?**
A sensible prior favouring semantic matching. Honestly, on this benchmark BM25 alone did slightly better than dense alone, so a 0.5/0.5 or keyword-leaning split might be as good. It's configurable and changeable live with `/settings`.

**Q: Bi-encoder vs cross-encoder?**
A bi-encoder (MiniLM embedder) encodes query and passage separately, so passages can be pre-computed: fast, good for searching everything. A cross-encoder reads query and passage together with full attention: much more accurate but costs one forward pass per pair, so it's only used on the top 10 candidates.

**Q: Your reranker didn't improve metrics. Why keep it?**
Its scores are calibrated relevance signals that drive the evidence gates: the corrective search and the "not found" refusal. Without it, I'd need another way to detect unanswerable questions. If someone wants speed, `/settings rerank false` turns it off; the trade is weaker no-answer detection.

**Q: Why might the reranker not help ranking here?**
Small corpus (115 chunks) where hybrid + planner already reach R@5 1.00, so there's no headroom. Also ms-marco is trained on web search queries, while these are lecture notes and slides. On a bigger, noisier corpus I'd expect it to help more.

**Q: Why blend rerank rank with hybrid rank instead of replacing it?**
Measured: pure rerank (w=1.0) dropped R@5 to 0.979 and R@1 to 0.771; the 0.5 blend kept 1.000 and 0.854. The blend keeps the hybrid signal when the cross-encoder is wrong.

**Q: How do you handle questions the documents can't answer?**
Two layers. A deterministic gate: top rerank score below -9 → "not found" with no LLM call (zero cost, zero hallucination risk). Then the prompt: the model must output `NOT_FOUND` if sources don't contain the answer. 4/4 no-answer questions refused, 0 answerable questions wrongly refused.

**Q: How did you pick -9 and -2?**
From data: I logged the top cross-encoder score for every benchmark question. Lowest answerable was -8.06, three of four no-answer questions were below -9.8. -9 separates them. -2 is a "weak but maybe" zone that triggers one retry with a rewritten query. I'd re-run the threshold script on a new corpus, since these are corpus-dependent.

**Q: How do you verify citations?**
Deterministically after generation: normalise odd formats, remove numbers that don't exist, join orphan citation lines to the claim above, prune citations whose source shares little vocabulary with the claim, add a citation to a long uncited claim when one source clearly contains it. Then each citation maps to a document and page. No second LLM call, so no extra latency or cost.

**Q: Isn't word-overlap a weak faithfulness check?**
Yes, and I say so in the docs. It under-rates correct paraphrases and can't catch a sentence that reuses the source's words with the wrong meaning. It's cheap and deterministic, good for regressions. The next step is an NLI model or an LLM judge on a sample.

**Q: How does follow-up handling work, and why not always rewrite with the LLM?**
Heuristics (pronouns, leading phrases like "what about", very short questions) decide if rewriting is needed; only then the LLM rewrites using the last turns. Always rewriting would add a model call (latency + cost + rate limits) to every question and can distort standalone questions. Follow-up recall went 0.33 → 1.00.

**Q: How do you stop memory from being cited as fact?**
Memory goes in a separate prompt section labelled "not a source, do not cite", summaries are labelled "model-generated, may be imperfect", and citation numbers only exist for retrieved chunks. Validation removes anything else.

**Q: Chunking choice?**
Recursive character splitting at 1000 chars with 150 overlap keeps paragraphs and sentences together where possible, overlap protects facts on boundaries, page numbers are kept for citations. Changing it re-chunks automatically. I didn't benchmark other sizes; that's a fair next experiment.

**Q: Why FAISS flat index, not HNSW or IVF?**
At hundreds to a few thousand chunks, exact search takes milliseconds and has perfect recall. HNSW/IVF trade recall for speed at scale. I'd switch at roughly 100k+ chunks, or move to a vector DB if I needed multi-user and filtering at scale.

**Q: Why SQLite instead of a vector database?**
Single user, local tool. SQLite gives transactions, crash safety and zero setup. FAISS is a derived index rebuilt from SQLite, so a corrupt index file is never data loss.

**Q: How does incremental indexing work?**
Size + mtime check first, SHA-256 when needed. Unchanged files skipped. Embeddings cached by (model, text hash), so re-chunking a changed file only embeds new text. Start + sync on an unchanged index takes 0.1 s.

**Q: How do you handle provider failures and rate limits?**
Classify errors: rate limits, timeouts, 5xx → retry with exponential backoff and jitter, honouring Retry-After. Auth or bad request → no retry, next provider. Fallback is always reported in the answer. A failed stream emits a reset so text from two providers never mixes. If everything fails, an extractive answer clearly labelled.

**Q: How do you make latency good on free tiers?**
`reasoning_effort=low` halved completion tokens; rerank pool 10 instead of 20; rerank score cache; skipping the LLM rewrite unless needed; skipping the LLM entirely for no-answer; prewarming the connection. p50 1.01 s.

**Q: How did you test it without calling APIs?**
`tests/fakes.py` has a hash-based deterministic embedder and a scripted fake LLM. That covers indexing, fusion, the planner, citation parsing, memory scoping, retry and fallback, the engine state machine, slash commands, and the Textual app via headless `run_test()`. 151 tests.

**Q: Why build your own eval instead of using RAGAS?**
I needed chunk-level relevance labels that survive re-chunking (each evidence entry is a source + a phrase the passage must contain), plus question types like follow-ups and no-answer that generic datasets don't cover. RAGAS-style LLM judging is a good addition for answer quality.

**Q: What's the biggest weakness of your eval?**
It's small: 24 answerable questions, so one question moves R@5 by about 0.04. I wrote the questions myself. Correctness is a keyword proxy. So treat differences under ~0.04 as noise. Next: more questions, a second annotator, an LLM or NLI judge.

**Q: What would break at scale?**
FAISS flat and in-memory BM25 at millions of chunks; SQLite with many concurrent writers; the single-user TUI; the API handling one question at a time. The engine design (one service, events) would survive; storage and serving would change.

**Q: Security concerns?**
Keys only from env, never logged or exported. API bound to localhost with a body limit. Prompt injection inside documents is a real risk: a PDF could say "ignore your rules". Mitigations today: strict system rules and citation checks. Not done: an injection classifier on chunks.

---

## 8. Cross-questions (where interviewers push)

**"Recall@5 of 1.00 sounds too good."**
It's 24 questions on 115 chunks that I labelled myself, so it shows the system has no blind spots on this set, not that it's perfect. I report it with that caveat. The more convincing number is the delta from v1 on the same set: 0.75 → 1.00.

**"Did you tune on your test set?"**
Partly, yes, and I'm upfront about it. Thresholds and pool size were chosen on the same 28 questions. There's no held-out set. With more data I'd split dev and test.

**"Your citation improvement: was it the prompt or the repair?"**
I changed both together, so I can't separate them from that run. Each answer logs how many citations repair added and pruned, so it's measurable next time with an ablation.

**"Your latency went from 4.98 s to 1.01 s. Isn't that misleading?"**
Yes, if quoted like that, and I don't. The old run was throttled by Groq's free tier. The fair comparison is the old settings rerun with the same pacing: 1.37 s → 1.01 s, about 26% faster.

**"Why not just use LangChain or LlamaIndex?"**
v1 did. I replaced the core because I needed control over things those abstractions hid: stable chunk ids, the tokenizer, per-stage timings, citation repair, explicit fallback. I still use LangChain's text splitter and loaders where they're good.

**"What happens with scanned PDFs?"**
The main loader extracts text with PyMuPDF; scanned pages have no text layer. The classic pipeline has optional OCR / vision. In the new engine that's a gap.

**"Why a terminal app? Who uses that?"**
It's built for developers and students who live in the terminal, and it kept the focus on the engine. The engine is UI-independent: a local JSON API already exists, so a web front end is a thin layer.

**"How would you know if it gets worse in production?"**
Every answer is saved with sources, stage timings, provider, tokens, citation-support and invalid-citation counts. I'd track the not-found rate, citation-support, fallback rate and p95 latency over time, and rerun the benchmark in CI on every change.

**"What would you do differently?"**
Write the benchmark before writing v1. Get a second person to label questions. Add a held-out test set. Ablate prompt vs repair separately.

---

## 9. PM interview questions

**Q: Who is the user and what problem does it solve?**
First, me: I built it for my own studying and to learn how LLMs can be made more reliable. The wider user it fits is students and engineers with a pile of PDFs, notes and slides who need answers they can trust and check. The pain isn't "no answer", it's "an answer I can't verify". So the product promise is: every claim has a source you can click, and it says "not found" instead of guessing.

**Q: What's the core value metric?**
Trusted answers: answers that are correct and correctly cited. Proxies I measure: citation correctness (0.903), not-found accuracy (4/4), false not-found (0), correctness (0.958). In a live product I'd add: share of answers where the user expanded a source (they checked), thumbs up/down, and repeat usage.

**Q: How did you prioritise what to build?**
I ranked the 18 audit problems by user impact. Correctness first: wrong or uncited answers break trust, which is the whole product. Then measurement, so every later change could be judged. Then reliability (storage, incremental indexing), then memory and follow-ups, then UI polish last.

**Q: What trade-offs did you make?**
- **Quality vs latency:** kept the reranker (+~300 ms) for reliable "not found", but halved its pool.
- **Honesty vs looking smart:** the system refuses rather than guesses. A wrong confident answer costs more trust than "not found".
- **Cost:** built entirely on free tiers and local models, with fallback across 4 providers so one rate limit doesn't kill an answer.
- **Scope:** single-user local tool, not multi-tenant SaaS.

**Q: What does "not found" mean for user experience? Won't users get frustrated?**
On the benchmark it never refused an answerable question (0 false not-found). The message explains why ("the closest passages are unrelated"), and partial answers say what's missing instead of refusing outright. The thing I'd watch in production is the false not-found rate.

**Q: How do you measure success?**
Use the full answer in section 1c: three layers (retrieval, answers, speed and reliability) with the real numbers, then what you'd track with real users.

**Q: Why did you build this if it has no users?**
It was built for me, as a tool I actually use and as a way to learn how to make LLMs trustworthy: retrieval, grounding, citations, refusal, fallback and evaluation. Treating myself as the first user kept it honest: I couldn't fake whether an answer was right, because I was the one studying from it.

**Q: How would you measure success after launch?**
- North star: weekly questions answered with at least one source opened or no complaint.
- Quality: citation correctness on a weekly sampled set, thumbs-down rate, false not-found reports.
- Reliability: p95 latency, provider fallback rate, error rate.
- Adoption: documents indexed per user, questions per session, 4-week retention.

**Q: How would you test a change before shipping?**
Run the benchmark (retrieval and answers) and compare against the last saved run in `evaluation/results/`. Any drop beyond noise (~0.04 on R@5) blocks the change. Then a small A/B on real usage if available.

**Q: What's next on the roadmap and why?**
1. Bigger, independently labelled eval set (everything else depends on measurement I trust).
2. OCR for scanned PDFs (common real-world document type, currently a gap).
3. A web UI on the existing API (widens the audience beyond terminal users).
4. Better faithfulness checks (NLI or LLM judge) to catch subtle errors.
5. Multi-user: auth, per-user indexes, Postgres + a vector DB.

**Q: What would you cut if you had half the time?**
Themes, memory summaries and the classic shell. Keep: hybrid retrieval, citation verification, the not-found gate and the benchmark. Those are the product.

**Q: How would you price or monetise it?**
Free local version (bring your own keys), paid hosted version priced per seat with document and question limits, since LLM and storage costs scale with usage. Team plans with shared knowledge bases. Enterprise: on-prem, since documents are sensitive.

**Q: Biggest risks?**
- **Trust risk:** one confidently wrong cited answer. Mitigation: evidence gates, verification, visible sources.
- **Provider risk:** free tiers change limits and drop models (that happened: v1's default model was retired). Mitigation: four providers, configurable models, explicit fallback.
- **Privacy:** documents go to a third-party LLM. Mitigation: local option, clear disclosure; keys never stored.
- **Prompt injection** from documents: not fully solved.

**Q: How do you know users want citations?**
Assumption, honestly, based on my own use and the core RAG complaint (hallucination). I'd validate by tracking how often sources get expanded and interviewing users about whether they'd trust an answer without one.

**Q: A stakeholder wants it 2x faster. What do you do?**
Show where time goes: the engine is ~0.3 s, the rest is the LLM. Options with their costs: turn the reranker off (fast, weaker not-found detection), smaller/faster model (risk to quality), shorter context budget (risk to recall). I'd run each through the benchmark and bring back the trade-off table, not just pick one.

**Q: Tell me about a time data changed your mind.**
I expected the cross-encoder to be the biggest quality win. The benchmark showed it didn't improve ranking at all here; the real wins were fixing chunk ids, the tokenizer and the candidate pool, and the query planner for follow-ups. I kept it for the not-found gate and cut its cost in half instead.

---

## 10. Don't say this

- Don't say "100% accurate". Say "recall@5 of 1.00 on a 24-question set I labelled".
- Don't quote 4.98 s → 1.01 s as a speed-up. The fair number is about 26% faster.
- Don't say the reranker improved retrieval. It didn't here; it powers the gates.
- Don't say it's production SaaS. It's a single-user local tool with a local API.
- Don't claim OCR support in the new engine.
- Don't say faithfulness is "measured by an LLM judge". It's a lexical overlap proxy.

---

## 11. Five-minute demo script

1. `python main.py` and point out the header: documents, chunk count, provider.
2. Ask a simple question ("What is the difference between TCP and UDP?"). Show the thinking panel stages with real timings, then the cited answer, the provider footer and the citation-support score. Click a source to expand it.
3. Follow up with "what about its disadvantages?" and point out the rewritten query shown in the thinking panel ("searched as: ...").
4. Ask something not in the documents. Show the instant "not found" and that no LLM call was made.
5. `/sources`, `/settings rerank false` and ask again to show the latency trade-off.
6. `/documents` to show incremental indexing status.
7. Close on the eval table: v1 0.75 → 1.00 recall@5, citations 0.903.
