# Hybrid RAG: Every Metric, Every Choice, Every Trade-off

A companion to `INTERVIEW_PREP.md`. That file is the pitch and the Q&A; this one is the reasoning behind each decision, so you can answer any "why this and not that?" without guessing.

Every number here comes from `EVALUATION.md` and `evaluation/results/`. Where a value was a sensible default rather than something I tuned, this file says so. Interviewers respect "I didn't tune that, here's why it's reasonable" far more than an invented justification.

**The one principle behind all of it:** measure first, change one thing, keep it only if the number moved and nothing else broke. Cheap deterministic checks before expensive model calls. Be honest about what a number can't prove.

---

## Part 1: The metrics

### 1.1 The test set they all run on

- 28 questions over 3 PDFs (115 chunks): 10 simple, 5 multi-step, 3 multi-doc, 3 ambiguous, 3 follow-up, 4 no-answer.
- Each question has **evidence labels**: a source file plus a phrase the right chunk must contain (for example `AI-Intro` + "turing test proposed by alan").
- Answerable questions also have **answer keywords**: the facts a right answer must mention (for example `turing`, `1950`).
- I wrote the labels by reading the indexed chunks, not with a model.

**Why phrase labels instead of chunk ids?** Chunk ids change whenever chunk size or overlap changes. A phrase label still works after re-chunking, so I could compare chunking settings without relabelling.

**Why mix question types?** An average over only simple questions hides the failures. Typing the questions showed the real weak spot: follow-ups were at 0.33 recall in v1 while everything else looked fine.

**Why include no-answer questions?** A RAG system that always answers will make things up. Without negative examples you can't measure whether it knows when to stop.

**Trade-off:** 28 questions is small. One question moves recall@5 by about 0.04, so I treat differences under that as noise. A bigger set costs labelling time; for a personal project, a small honest set beat a large auto-generated one I couldn't trust.

### 1.2 Retrieval metrics (did we find the right passages?)

Measured over the 24 answerable questions, with no LLM in the loop, so they're fast, free and repeatable.

| Metric | What it measures | How it's computed | Why I use it | Its blind spot |
|---|---|---|---|---|
| **Recall@5** (main one) | Did the evidence make it into what the model sees? | Share of a question's evidence entries covered by the top 5 chunks | The model only sees the top 5. If the evidence isn't there, no prompt can save the answer. This is the ceiling on answer quality | Doesn't care about order inside the top 5 |
| **Recall@1** | Is the best chunk actually first? | Same, top 1 only | Models lean on the first source; a good #1 matters | Harsh on multi-fact questions |
| **MRR** | How high is the first relevant chunk? | 1 / rank of the first relevant chunk, averaged | Simple read on ranking quality | Only counts the first hit |
| **NDCG@5** | Is the whole ranking good? | Rank-weighted gain, divided by the best possible ordering. A chunk only gains for evidence not already covered above it | Rewards putting all needed evidence high, not just one piece | Harder to explain in one sentence |
| **Precision@5** | How much of the top 5 is relevant? | Relevant chunks / 5 | Shows how much noise reaches the model | Capped low by design: a 1-fact question can at best score 0.2 |
| **p50 / p95 latency** | Speed of retrieval | Median and 95th percentile wall-clock per question | p50 is the typical feel, p95 is the bad-day feel. Averages hide spikes | Machine-dependent |

**Results:** R@5 0.750 → 1.000, R@1 0.458 → 0.854, MRR 0.622 → 0.972, NDCG@5 0.644 → 0.966, follow-up R@5 0.33 → 1.00. Precision@5 0.208 → 0.283 (low by nature, see above).

**Why recall is the lead metric, not precision:** a missing fact can't be recovered later; an extra irrelevant chunk mostly costs a few tokens and is filtered by the context floor and the prompt. So I optimise "don't miss" first and clean up noise after.

### 1.3 Answer metrics (is the answer right and honest?)

Run through the full engine with a real LLM (Groq gpt-oss-20b).

| Metric | What it measures | How it's computed | Why | Blind spot |
|---|---|---|---|---|
| **Correctness** | Did the answer state the right facts? | Share of the expected keywords present in the answer | Cheap, deterministic, reproducible, no judge model to argue with | Rewards a wrong answer that uses the right words; marks down a correct paraphrase ("in 1950" vs "mid-century") |
| **Citation correctness** | Do the `[n]` citations point at the right passages? | Share of cited chunks that match the evidence labels; 0 if nothing is cited | Citations are the trust feature. A right answer with wrong citations teaches the user to stop checking | Doesn't check each sentence against its own citation, only the set |
| **Faithfulness** | Is each cited sentence actually supported by what it cites? | For each cited sentence, share of its content words found in the cited chunk, averaged (`citation_support`) | Catches "cites a real source that says something else". Same function shows in the UI, so users see it too | Word overlap: under-rates correct paraphrases. The real number is likely higher than 0.744 |
| **Context relevance** | How much of what we sent the model was relevant? | Relevant chunks sent / all chunks sent | Tells me if we're wasting tokens or confusing the model | Moved 0.604 → 0.597, i.e. no change; fine |
| **Not-found accuracy** | Does it refuse exactly when it should? | Correct refuse/answer decisions / all questions | Measures honesty | Only 4 negative questions |
| **False not-found** | Did it refuse something it could answer? | Count of answerable questions that got "not found" | The most annoying failure for a user; held at a hard 0 | |
| **Tokens in / out** | Cost | Average prompt and completion tokens | Cost and latency both scale with tokens | |
| **Fallbacks, errors** | Reliability | Count of answers that needed a backup provider, count of crashes | A metric only counts if the run finished | |

**Results:** correctness 0.958 (both runs), citation correctness 0.785 → 0.903, faithfulness 0.576 → 0.744, not-found 4/4 with 0 false refusals, 0 errors, 0 fallbacks, tokens 857 in / 138 out.

**Why not an LLM judge or RAGAS?**
- A judge is another model with its own errors, cost, rate limits and run-to-run variance. On a free tier, every eval run would cost hundreds of extra calls and wouldn't give the same number twice.
- Deterministic metrics let me tell whether a 0.02 change came from my code or from the judge's mood.
- Trade-off: I accept rough proxies in exchange for numbers I can reproduce. The next step I'd take is an LLM judge, checked against a few human-graded answers first, so I know how much to trust it.

**Why not BLEU / ROUGE?** They compare against one reference answer's wording. A RAG answer can be correct in many phrasings; keyword facts plus citation checks fit the question "did it say the right facts and cite them honestly?" better.

### 1.4 Speed, cost and reliability metrics

| Metric | Number | Why it matters |
|---|---|---|
| Answer latency p50 / p95 | 1.01 s / 1.56 s | Feels interactive. About 26% faster at p50 than the old settings measured the same way |
| Retrieval latency | ~315 ms with rerank, ~22 ms without | Shows the reranker is the only slow retrieval stage |
| Cold start | ~22 s → 14.2 s | First impression; most of it is loading two models |
| Unchanged-index start + sync | 0.1 s | Restarting shouldn't re-index |
| Memory | 577 MB | Runs on a normal laptop |
| Tests | 151, offline | Changes are safe to make |

**A measurement trap I hit (good story):** the first answer run showed p50 4.98 s. Most of that was Groq's free-tier throttling because questions were sent back to back. I added a pause between questions (not counted in the timing) and reran the old settings the same way: p50 1.37 s. Comparing against 4.98 s would have claimed an 80% speed-up that wasn't real. I compared against 1.37 s instead.

### 1.5 How I decided something was "good"

1. **Against a baseline, not a target number.** Every change ran on the same 28 questions before and after.
2. **Keep only non-regressing wins.** A change stayed if it improved its target metric and didn't hurt the others.
3. **Some lines are hard rules:** 0 false refusals, 0 errors.
4. **Read the failures by hand** before trusting an average.
5. **Treat differences under ~0.04 recall as noise** (one question).

---

## Part 2: Every choice, the alternatives, and why

Format for each: **Chose → Alternatives → Why → Trade-off / evidence.**

### 2.1 Overall architecture

**One engine, thin front ends.**
- Chose: all logic in `RAGEngine`; the terminal UI, CLI and local API only call `ask()` and render events.
- Alternatives: logic inside the UI (as parts of v1 did); a framework pipeline.
- Why: testable without a terminal; one code path means a fix lands everywhere; the UI shows real stage timings from the engine instead of fake progress.
- Trade-off: more upfront structure than a script.

**Own pipeline instead of LangChain / LangGraph.**
- Chose: plain Python modules (index, query, retrieval, answer, providers, memory).
- Alternatives: keep v1's LangChain + LangGraph build. (It's still there as `--classic`, with its own index.)
- Why: v1's bugs were hidden inside framework glue: chunk ids colliding, `str.split()` as the BM25 tokenizer, fusion that could only reorder 4+4 docs, a pickled docstore. I needed control over every step to measure and fix each one. Fewer dependencies, easier to test with fakes.
- Trade-off: I own more code, and lose framework integrations I'd get for free. For a project whose goal was understanding, owning the code was the point.

### 2.2 Language: Python 3.11+

- Alternatives: TypeScript, Go.
- Why: sentence-transformers, FAISS, tiktoken, rank-bm25 and the PDF loaders are all first-class in Python. The ML ecosystem decides this.
- Trade-off: slower cold start and higher memory than a compiled language (577 MB, mostly the models, not Python).

### 2.3 Loading and cleaning

- Chose: PyMuPDF for PDFs (pypdf as fallback), python-docx, openpyxl/pandas; Unicode NFKC normalisation and de-hyphenation.
- Alternatives: pypdf only; an OCR / layout model (unstructured, OCR services).
- Why: PyMuPDF is fast and keeps page numbers, which citations need. Fallback means one odd PDF doesn't kill indexing. De-hyphenation fixes words split across lines that break both BM25 and embeddings.
- Trade-off: scanned PDFs (images) aren't read; that needs OCR, which is slow and heavy. A file that fails is recorded with its error and the rest still index.

### 2.4 Chunking: recursive splitter, 1000 characters, 150 overlap

- Alternatives: fixed-size token chunks, sentence chunks, semantic chunking (split where embeddings change), whole pages.
- Why recursive: it splits on paragraphs first, then lines, then sentences, so chunks usually hold one complete idea.
- Why ~1000 characters (~200-250 tokens): big enough to hold a definition plus its context, small enough that 5 chunks fit easily in a 3000-token budget and a chunk is mostly about one thing.
- Why 150 overlap: a fact sitting on a boundary appears whole in at least one chunk.
- Honest note: 1000/150 is a standard default I did not tune. Because the gold labels are phrases, re-tuning it later wouldn't need relabelling.
- Trade-off: overlap duplicates some text (handled by near-dup removal); bigger chunks would raise recall but add noise and tokens; smaller ones would lose context.

**Stable chunk ids (document + page + ordinal).** v1 used `source::chunk_index` with the index restarting every page, so different chunks got the same id and were silently dropped during dedup. A bug fix that showed up directly in recall.

### 2.5 Embeddings: all-MiniLM-L6-v2 (384 dimensions)

- Alternatives: bigger local models (bge-base, e5-large), API embeddings (OpenAI, Gemini).
- Why: free, local, private (documents never leave the machine for search), fast on CPU, small index.
- Trade-off: weaker on subtle meaning than larger models. I compensated with BM25 rather than a bigger model: on this corpus **BM25 alone (R@5 0.896) beat dense alone (0.854)**, and fusing them reached 0.958. Hybrid gave more than a model swap would likely have, without the cost.
- Embedding cache keyed by model + text hash: changing nothing means embedding nothing; switching models doesn't reuse wrong vectors.

### 2.6 Vector index: FAISS IndexFlatIP on normalised vectors

- Alternatives: approximate indexes (HNSW, IVF), a vector database (Chroma, Qdrant, pgvector, Pinecone).
- Why flat: exact search. With normalised vectors, inner product = cosine similarity. At hundreds to low thousands of chunks, exact search is milliseconds, and approximate search would add recall loss and tuning for no benefit.
- Why not a vector DB: another server or service to run, for a local single-user app. SQLite already stores everything; FAISS is just a fast derived view.
- Trade-off: flat search is O(n). Somewhere around hundreds of thousands of chunks I'd switch to HNSW. That's a config-level change, not a redesign.
- FAISS is rebuilt from cached vectors if its manifest doesn't match SQLite (say the app died mid-write), so it can never silently drift.

### 2.7 Keyword search: BM25 with a custom tokenizer

- Alternatives: no keyword search; SQLite FTS5; Elasticsearch / OpenSearch; learned sparse (SPLADE).
- Why BM25: exact terms like "port 443", "802.11", "IPv4", acronyms and names are where embeddings blur and users notice.
- Why a custom tokenizer: v1 split on spaces, so "TCP," never matched "tcp". Mine lowercases, keeps tokens like `ipv4`, `802.11`, `c++`, and drops stop words.
- Why in-memory rank-bm25 and not FTS5 or Elasticsearch: tiny corpus, rebuilt in milliseconds, zero infrastructure.
- Trade-off: rebuilt on every start and fully in RAM; fine here, wouldn't scale to millions of chunks.

### 2.8 Fusion: weighted Reciprocal Rank Fusion, k = 60

`score = Σ wᵢ / (60 + rankᵢ)`, dense weight 0.6, BM25 0.4.

- Alternatives: score fusion (normalise both scores, then add); only the better retriever; a learned fusion model.
- Why ranks, not scores: cosine (0 to 1) and BM25 (unbounded, depends on the query) aren't on the same scale. RRF needs no calibration and is robust to outliers.
- Evidence: I implemented min-max weighted score fusion too. RRF scored R@5 0.958 vs 0.938 for score fusion.
- Why k = 60: the standard value from the original RRF paper. It flattens the curve so a chunk found by both retrievers beats one that's first in only one (worked example: ranks 1 and 3 in both → 0.0162; rank 1 in dense only → 0.0098).
- Why 0.6 / 0.4: a mild lean to meaning over exact words, since most questions are phrased in natural language. Honest note: this is a reasonable default I did not grid-search; BM25 being strong here suggests a 0.5 / 0.5 test is worth running.
- Trade-off: RRF throws away score magnitude, so "barely first" and "far ahead" look the same. That's why the reranker's real scores are used for the evidence gates.

### 2.9 Candidate pool: fetch 20 from each, keep 5

- Alternatives: fetch only top 5 from each (v1 effectively did 4 + 4).
- Why: fusion can only help if it has candidates to reorder. A chunk at rank 15 in dense and rank 2 in BM25 should be able to win.
- Trade-off: a few more milliseconds. Hybrid retrieval is still ~15 ms.

### 2.10 Query planning: rewrite, decompose, expand acronyms

- **Follow-up rewrite, heuristic first.** An LLM rewrite only runs when there's history and the question looks like a follow-up (starts with "what about", "and", "tell me more", has a pronoun, or has two or fewer content words). Alternative: rewrite every question with an LLM. Why not: an extra call on every question for nothing; most questions are standalone. Result: follow-up R@5 0.33 → 1.00. Trade-off: a follow-up phrased unusually could be missed by the heuristic.
- **Decomposition with regexes** ("difference between A and B", "A vs B", several questions in one message). Alternative: ask an LLM to decompose. Why not: regexes are free, instant and predictable for the common patterns. Trade-off: unusual phrasings aren't split.
- **Acronym expansion mined from the corpus** ("User Datagram Protocol (UDP)", with a check that the initials match). Alternative: a hand-written dictionary. Why: adapts to whatever documents are loaded, no maintenance. Trade-off: only knows acronyms the documents define.
- **Multi-query merge.** Each query variant is fused on its own, then variants are merged with RRF again (equal weights), so no single variant dominates.

### 2.11 Near-duplicate removal: 5-word shingles, Jaccard ≥ 0.85

- Alternatives: exact-match dedup only; embedding-similarity dedup.
- Why: overlapping chunks and repeated slides otherwise fill the 5 slots with the same text. Shingle Jaccard is cheap, deterministic and catches "same text, slightly different edges".
- Why 0.85: high enough that two chunks saying different things about the same topic both survive.
- Trade-off: misses paraphrased duplicates (embedding dedup would catch those, at a cost).

### 2.12 Reranker: cross-encoder ms-marco-MiniLM-L-6-v2, pool 10, blended 50/50

- Alternatives: no reranker; a bigger reranker (bge-reranker); an API reranker (Cohere); LLM-as-reranker.
- What it does differently: the embedder encodes question and chunk separately; the cross-encoder reads them together, so it judges relevance more precisely. Too slow to run on everything, so only on the top candidates.
- **The honest finding:** on this corpus it does **not** improve ranking. Pure rerank (weight 1.0) dropped R@5 to 0.979 and MRR to 0.910. The 50/50 blend with the hybrid rank matches "no rerank" (R@5 1.000, MRR 0.972) and is a hair lower on NDCG (0.966 vs 0.970), while costing ~300 ms per question, ~12 s at startup and ~450 MB.
- **So why keep it on?** Its scores are real relevance scores, and they drive two things the ranking metrics don't measure: the weak-evidence corrective search and the no-answer gate. Without it, I'd lose a calibrated "is there any evidence at all?" signal. It's one setting to turn off for speed.
- Why blend instead of pure rerank: pure rerank threw away the hybrid ranking's knowledge and did worse; blending keeps both.
- Why pool 10 and not 20: cost grows with the number of pairs scored. Pool 10 cut rerank time 551 → 315 ms with no metric lost (R@5 actually 1.000 vs 0.979). Pools 12, 15, 20 and 30 were all measured; none did better.
- 4096-entry LRU cache of (query, chunk) scores: a corrective search or repeated question doesn't pay twice.

### 2.13 Diversity cap: at most 3 chunks per document

- Alternative: pure ranking; MMR (maximal marginal relevance).
- Why: one long PDF can otherwise take all 5 slots, so a multi-document question loses its second source. A cap is simpler and more predictable than MMR. Back-filled if fewer than 5 remain.
- Trade-off: a question fully answered by 4 chunks of one document gets 3 of them.

### 2.14 Evidence gates: corrective search below -2, "not found" below -9

- Alternatives: always answer and trust the prompt; ask the LLM to grade relevance (self-RAG style); fixed similarity cutoffs on cosine.
- Why the reranker logit: it's a sharper relevance signal than cosine, and roughly calibrated (relevant > 0, unrelated < -8).
- **Why -9 (data, not a guess):** the lowest answerable question scored -8.06; no-answer questions scored -9.81, -11.07, -11.26 and -1.34. -9 sits below every answerable question and above three of four no-answer ones. Those three are refused **without calling the LLM**: zero cost, zero chance to hallucinate.
- The fourth (-1.34) shares vocabulary with the corpus. It reaches the model, and the prompt's NOT_FOUND rule catches it. **Two layers:** a cheap deterministic gate, then the prompt as backup.
- **Why -2 for the corrective search:** relevant passages usually score above 0, so below -2 the evidence is shaky but not hopeless. Being wrong here is cheap: the worst case is one extra search, so this threshold can be generous, unlike the -9 refusal. It runs one LLM rewrite + re-search and keeps whichever result scored higher. Only one, to cap cost and latency. Honest note: -2 was picked from the score scale, not tuned the way -9 was.
- Context floor `max(-6, top - 10)`: drops chunks that are clearly worse than the best one, but always keeps the best.
- Trade-off: thresholds are tuned to this reranker and this corpus. A new domain should rerun the thresholds eval (it's one command). The gap between -8.06 and -9 is narrow, so I'd watch false refusals first with real users.

### 2.15 Context packing: 3000-token budget, counted with tiktoken

- Alternatives: no budget; a bigger budget; character-based counting.
- Why 3000: 5 chunks of ~250 tokens plus headers fit easily, leaving room for conversation context and the answer. Smaller prompts are faster and cheaper (857 prompt tokens average).
- Why tiktoken: real token counts, with a chars/4 fallback if it's unavailable.
- Trade-off: a very long answer needing many chunks could be cut; the floor and ranking decide what's dropped.

### 2.16 Prompt and citation format

- Chose: numbered sources `[1] (file, page 3)`, a rule to cite every factual sentence, cite only sources that directly state the fact, citations at the end of each bullet or in the last table cell, `NOT_FOUND` as the first line when sources don't answer, conversation context marked "not a source, do not cite".
- Alternatives: free-form answers; JSON output with claim-to-source mapping; quoted spans.
- Why numbered inline citations: easy for the model, easy to parse, easy for a user to click. JSON output is brittle with small models and breaks streaming.
- Why memory is never citable: the conversation can contain the user's own wrong statements; only document chunks are evidence.
- Trade-off: the model doesn't always follow the format, which is why the next step exists.

### 2.17 Citation repair: deterministic, after generation

- Steps: normalise odd formats (gpt-oss writes `【1】`), drop citation numbers that don't exist, join citation-only lines to the line above, prune weak extra sources (under 20% word overlap **and** under half the best), auto-cite an uncited claim of 4+ content words to a source holding at least 40% of its words.
- Alternatives: a second LLM call to verify each claim; just trusting the model.
- Why deterministic: no extra cost or latency, no extra rate-limit risk, same input gives same output, fully unit-tested.
- Why those thresholds: 20% and "half the best" together mean a source is only pruned when it's both weak and clearly worse than a sibling, so a legitimate second source survives. 40% and 4+ words keep auto-cite from attaching sources to short generic sentences.
- Evidence: citation correctness 0.785 → 0.903, faithfulness 0.576 → 0.744. Honest note: the prompt change and repair were measured together, so I can't split the credit.
- Trade-off: word overlap can't verify meaning. An LLM verifier would catch paraphrases, at the cost of a call per answer.

### 2.18 LLM and providers

**Default: Groq, `openai/gpt-oss-20b`.**
- Alternatives: GPT-4-class APIs, Claude, a bigger open model, a local model (Ollama).
- Why: free tier, very fast inference (p50 1.01 s end to end), open-weights model, good enough at "answer from these sources with citations". With strong retrieval, the generator's job is mostly reading comprehension, so a small fast model is enough. Correctness was 0.958.
- Why not local: on a CPU laptop a local model would be several times slower, and RAM already holds two models.
- Trade-off: free tiers throttle. That's why retries and fallback exist.

**Four providers through one OpenAI-compatible client** (Groq, OpenRouter, Cerebras, Gemini).
- Alternatives: one provider; a separate SDK per provider; LiteLLM.
- Why: all four speak the OpenAI API, so one client and one code path covers them. Explicit order, configurable.
- Per-role models: rewrite / decomposition / summarisation can use a cheaper model than generation.

**`reasoning_effort = low`.**
- Alternative: medium (the earlier setting).
- Why: halved completion tokens (279 → 138) with no correctness loss. Most of the 26% speed-up came from this plus the smaller rerank pool.
- Trade-off: harder multi-step reasoning might benefit from medium; this corpus didn't need it.

**Temperature 0.2.** Grounded answers should be consistent, not creative. Low but not zero, to avoid repetitive phrasing.

**Retries and fallback.**
- Retry with exponential backoff, jitter, and respecting `Retry-After` on 429s, timeouts, connection errors and 5xx. Don't retry auth / bad-request errors; move to the next provider.
- Why classify: retrying a bad API key wastes time; failing fast on a 429 wastes an answer.
- **Explicit fallback:** the answer footer names the provider and model that actually wrote it. Silent fallback would hide quality changes from the user.
- **Reset event on a failed stream:** if provider A fails halfway, the UI clears the partial text before provider B starts. v1 glued two answers together.
- **Extractive fallback:** with no key or every provider down, the answer is the top passages quoted and labelled "extractive". Something useful beats an error. CLI exit code 2 signals it.
- **Prewarm:** one cheap call at startup opens the connection, saving about 1.3 s on the first question.

### 2.19 Memory

| Layer | Choice | Why | Trade-off |
|---|---|---|---|
| Short-term | Newest turns packed into 1200 tokens | Enough for follow-ups, small enough to keep prompts cheap | Older turns drop out of this window |
| Summary | Model-written after 12 messages, labelled "may be imperfect" | Keeps long chats coherent without sending everything | Costs a call; summary can be wrong, so it's labelled |
| History retrieval | BM25 over older messages, top 3 | Brings back the relevant old turn, not the whole log | Can miss a relevant turn phrased differently |
| Long-term notes | User-added via `/memory add` | User controls what's remembered | Manual |

- Everything is scoped to one conversation id, so nothing leaks between chats.
- **Memory helps interpret the question but is never evidence.** Only document chunks can be cited.
- Alternative: send the full chat history every time. Why not: cost grows with every turn, and old irrelevant turns distract the model.

### 2.20 Storage: SQLite in WAL mode

- Alternatives: pickle files (v1), JSON files, Postgres, a vector DB.
- Why: one file, transactional, crash-safe, no server, in Python's standard library. WAL lets the UI read while the engine writes. Holds documents, chunks, the embedding cache, conversations, memory and settings. FAISS is derived from it, not the other way round.
- Why not pickle: unsafe to load from an untrusted file, and fragile across versions.
- Why not Postgres: a server to run for a single-user local app.
- Trade-off: single-writer. Fine for one user; a multi-user server would want Postgres.

**Incremental sync.** Fingerprint by size + modified time, then SHA-256 if needed. Unchanged files cost nothing, changed files re-chunk, only new chunk texts are embedded, deleted files are removed. Result: restart with an unchanged index in 0.1 s instead of a full rebuild.

### 2.21 Interface: Textual terminal app (+ CLI and local API)

- Alternatives: Streamlit, Gradio, a web app, plain CLI.
- Why Textual: a real full-screen app in the terminal where I already work; async workers so the UI never freezes; a thinking panel showing real stage timings; headless testing; no browser or server.
- Why also a CLI and API: the CLI is scriptable and powers the eval; the API (127.0.0.1 only, 64 KB request cap, one question at a time) lets other tools use it safely.
- Trade-off: not shareable as a link and less familiar to non-technical users than a web page. For a personal tool, the right call; for real users I'd add a web front end on the same engine.

### 2.22 Config, logging, keys

- One validated settings object from `.env`. Bad values (weights outside 0 to 1, overlap ≥ chunk size, fetch_k < top_k) stop startup with a clear message. Alternative: read env vars wherever needed. Why not: errors show up as weird behaviour mid-answer instead of at startup.
- API keys only from the environment, never stored in the database, logs or exports.
- JSON-lines logs: easy to grep and to load into analysis tools.

### 2.23 Testing: 151 offline tests with fakes

- Alternatives: test against real APIs; no tests.
- Why fakes: tests run in seconds, never flake on rate limits, cost nothing, and can simulate failures (429s, half-finished streams, every provider down) that are hard to trigger for real.
- The real-API check is the eval, kept separate on purpose.
- Trade-off: fakes can drift from real provider behaviour; the live eval runs catch that.

---

## Part 3: Trade-offs at a glance

| Decision | Gained | Gave up |
|---|---|---|
| Own pipeline over LangChain | Control, testability, found 4 hidden bugs | Free integrations, more code to own |
| Small local embedder + BM25 | Free, private, fast, R@5 1.00 with planner | Some semantic nuance a big model would catch |
| FAISS flat | Exact results, zero tuning | Doesn't scale past ~100k+ chunks without switching |
| RRF | No score calibration | Score magnitude |
| Reranker on | Calibrated evidence gates, honest refusals | ~300 ms/question, ~12 s startup, ~450 MB, no ranking gain here |
| Rerank pool 10 | Rerank time 551 → 315 ms | Nothing measurable |
| Heuristic rewrite / regex decomposition | No extra LLM calls for most questions | Unusual phrasings missed |
| Gate at -9 | 3 of 4 refusals with no LLM call | Thin margin above the weakest answerable question (-8.06) |
| Deterministic citation repair | Free, reproducible, +0.118 citation correctness | Can't check meaning |
| gpt-oss-20b on Groq, low reasoning | Free, ~1 s answers, half the tokens | Throttling, weaker on hard reasoning |
| Deterministic eval metrics | Reproducible numbers | Rough proxies, under-rate paraphrases |
| SQLite | Zero ops, crash-safe | Single writer |
| Terminal UI | Fast to build, real timings, testable | Not shareable as a link |

---

## Part 4: "Why not X?" quick answers

- **Why not just use a bigger LLM?** Retrieval was the bottleneck: if the evidence isn't in the top 5, no model can answer. Fixing retrieval moved R@5 from 0.75 to 1.00; a bigger model can't do that.
- **Why not a vector database?** At this size it's a server for no benefit. FAISS flat + SQLite is exact, local and zero-ops.
- **Why not fine-tune the embedder or the LLM?** 28 labelled questions isn't training data, and the goal was to see how far you get without retraining. Hybrid search + planning got R@5 to 1.00 without it.
- **Why not long context (put whole documents in the prompt)?** Cost and latency grow with every token, models get worse at finding facts buried in long prompts, and you lose precise citations. 857 prompt tokens per answer vs tens of thousands.
- **Why not agentic RAG (let the model decide when to search)?** More calls, less predictable latency and cost. My one corrective search is a bounded version of the same idea, triggered by a score, not by the model.
- **Why not GraphRAG?** Useful for questions about relationships across a large corpus. Three PDFs don't need it.
- **Why not semantic chunking?** It costs an embedding pass at indexing and adds tuning. Recursive splitting already reached R@5 1.00 here.
- **Why not an LLM judge for eval?** Covered in 1.3: reproducibility and cost first; I'd add one later, checked against human grades.

---

## Part 5: What I'd change next, and why

1. **Bigger test set (100+ questions), some written by someone else.** Removes the "you labelled it yourself" weakness and shrinks the noise floor.
2. **LLM judge for correctness and faithfulness,** checked against ~30 human-graded answers before trusting it.
3. **Separate the prompt change from citation repair** in the eval, so each gets its own credit.
4. **Try fusion weights 0.5 / 0.5,** since BM25 alone beat dense alone here.
5. **Re-test the reranker on a bigger, messier corpus.** It may earn its keep on ranking there; if not, look for a cheaper "is there evidence?" signal.
6. **With real users:** track the share of answers whose citations users click and find correct, thumbs-down rate, false refusals reported, p95 latency and cost per answer.
