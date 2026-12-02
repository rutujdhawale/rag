# Commands and keys

Everything here is also shown inside the app with `/help`. Type `/` and press `Tab` to complete a command.

## Slash commands

| Command | What it does |
|---|---|
| `/help` | Commands and keys |
| `/new [title]` | Start a new conversation |
| `/sessions` | List conversations (number, title, message count, last update, id) |
| `/switch <number \| id \| title>` | Switch to another conversation; its messages are reloaded |
| `/rename <title>` | Rename this conversation |
| `/delete <number \| id \| current>` | Delete a conversation and its messages, summary and notes |
| `/history [n]` | The last n messages of this conversation |
| `/documents` | Indexed documents: type, pages, chunks, size, status, when indexed |
| `/documents sync` | Re-scan the data folder (incremental: only new or changed files are processed) |
| `/documents check` | Integrity check: every file present, every chunk embedded, FAISS matches SQLite |
| `/documents failed` | Files that failed to load or were skipped as duplicates, with the reason |
| `/documents remove <file>` | Remove a document from the index; the file is moved to `storage/trash/`, not deleted |
| `/sources [n]` | Sources of the last answer, or the full text of source n |
| `/memory` | Memory for this conversation: summary, long-term notes, documents cited |
| `/memory add [--here] <text>` | Save a long-term note (global, or only for this conversation with `--here`) |
| `/memory delete <id>` | Delete a note |
| `/memory clear [summary \| notes \| all]` | Clear the session summary, the notes, or both |
| `/memory export` | Export memory to a file |
| `/model` | Providers, whether each has a key, the model per role, and the fallback order |
| `/model <provider> [model]` | Send answers to that provider (and optionally that model) |
| `/web` | Web search status: key present, on or off, fallback threshold, checks |
| `/web on \| off` | Turn the web search fallback on or off. Saved across restarts |
| `/web <question>` | Answer this question with a web search, even if the documents look strong |
| `/settings` | Current retrieval settings |
| `/settings <key> <value>` | Change one: `top_k`, `fetch_k`, `fusion` (`rrf` / `weighted`), `semantic_weight`, `keyword_weight`, `rerank` (true / false), `rerank_pool`, `rerank_weight`, `max_chunks_per_source`, `dedup_threshold`. Saved across restarts |
| `/settings reset` | Back to the values from `.env` |
| `/theme [dark \| teal \| light]` | Switch theme, or cycle with no argument. Saved across restarts |
| `/clear` | Clear the screen (the conversation is kept) |
| `/clear history` | Delete this conversation's messages, summary and notes |
| `/copy` | Copy the last answer to the clipboard |
| `/export [md \| json] [path]` | Export this conversation; default `storage/exports/<title>-<time>.md` |
| `/quit` | Exit |

Aliases: `/exit` and `/q` for `/quit`, `/h` and `/?` for `/help`, `/docs` for `/documents`, `/session` for `/sessions`, `/s` for `/sources`.

## Keys

| Key | Action |
|---|---|
| `Enter` | Send |
| `Shift+Enter` / `Ctrl+J` | New line |
| `Up` / `Down` | Input history (on the first / last line of the prompt) |
| `Tab` | Complete a command |
| `Esc` | Cancel the running answer |
| `Ctrl+S` | Show or hide the sources of the last answer |
| `F2` | Cycle theme: dark → teal → light |
| `Ctrl+Y` | Copy the last answer |
| `PgUp` / `PgDn` | Scroll the conversation (mouse wheel works too) |
| `Ctrl+Home` / `Ctrl+End` | Jump to the top / back to the latest message |
| `Ctrl+L` | Clear the screen |
| `Ctrl+C` twice | Quit (within 2 seconds; the first press also cancels a running answer) |
| `Ctrl+Q` | Quit at once |

Mouse: click a source to expand its full text, click one of your own messages to put it back in the prompt and edit it, click "new output below" to follow a streaming answer again, and "load earlier" at the top of a long conversation to fetch older messages.

## Command line

```bash
python main.py                  # the TUI (syncs ./data first)
python main.py --no-sync        # the TUI without scanning ./data
python main.py -q "question"    # one answer, streamed token by token, with sources
python main.py -q "question" --web        # also search the web (needs TAVILY_API_KEY)
python main.py -q "question" --no-stream  # print only the finished answer
python main.py --check          # sync, then index, integrity and provider status
python main.py --rebuild        # re-chunk and re-index every document, then exit
python main.py --serve          # local JSON API on 127.0.0.1:8000 (--host, --port)
python main.py --classic        # the original v1 Rich shell (its own pipeline and index)
```

`-q` exits with code 0 for a model answer, 2 when it could only return extractive passages, 3 on a configuration error.

### Local API (`--serve`)

No web page, just JSON on the same engine:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
     -d '{"question": "What is the difference between TCP and UDP?"}'
```

The response has `answer`, `mode` (`llm`, `extractive` or `not_found`), `citations`, `llm` (provider, model, tokens, fallback), `stage_ms` and `total_ms`. Answers are saved only when you pass a `conversation_id`. Requests are answered one at a time; bodies over 64 KB are rejected.

Add `"web": true` to force a web search (400 when no `TAVILY_API_KEY` is set). Add `"stream": true` to get Server-Sent Events instead of one JSON body:

```bash
curl -N -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
     -d '{"question": "Who won the 2022 World Cup final?", "stream": true}'
```

Events: `stage`, `token` (`text`), `reset` (a provider failed mid-stream; drop the partial text), `web_search`, `web_results`, `fallback`, `retry`, then `done` with the same body as the plain response, or `error`.
