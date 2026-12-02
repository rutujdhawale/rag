"""
ui/commands.py

Slash-command router for the terminal UI. It is deliberately independent of
Textual: every command takes the engine, does its work and returns a
`CommandResult` that the UI renders. That keeps the commands unit-testable
(tests/test_ui_commands.py).
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional


COMMANDS: Dict[str, str] = {
    "/help": "Show commands and keys",
    "/new": "Start a new conversation  ·  /new [title]",
    "/sessions": "List conversations",
    "/switch": "Switch conversation  ·  /switch <number | id | title>",
    "/rename": "Rename this conversation  ·  /rename <title>",
    "/delete": "Delete a conversation  ·  /delete <number | id | current>",
    "/history": "Messages in this conversation  ·  /history [n]",
    "/documents": "Documents  ·  /documents [sync | check | failed | remove <file>]",
    "/sources": "Sources of the last answer  ·  /sources [n]",
    "/memory": "Memory  ·  /memory [add [--here] <text> | delete <id> | clear [summary|notes|all] | export]",
    "/model": "Providers and models  ·  /model [provider] [model]",
    "/web": "Web search tool (Tavily)  ·  /web [on | off | <question>]",
    "/settings": "Retrieval settings  ·  /settings [key value | reset]",
    "/theme": "Switch theme  ·  /theme [dark | teal | light]",
    "/clear": "Clear the screen  ·  /clear history deletes this conversation's messages",
    "/export": "Export this conversation  ·  /export [md | json] [path]",
    "/copy": "Copy the last answer to the clipboard",
    "/quit": "Exit",
}
ALIASES = {"/exit": "/quit", "/q": "/quit", "/h": "/help", "/?": "/help", "/docs": "/documents",
           "/session": "/sessions", "/s": "/sources"}


@dataclass
class CommandResult:
    text: str = ""                 # markdown to show in the chat log
    action: Optional[str] = None   # quit | clear_screen | reload_chat | sync | theme | refresh | copy | ask
    data: dict = field(default_factory=dict)
    error: bool = False


def suggestions(prefix: str) -> List[tuple]:
    """Commands matching what the user has typed so far (for the suggestion bar)."""
    p = prefix.strip().split(" ", 1)[0].lower()
    if not p.startswith("/"):
        return []
    return [(c, d) for c, d in COMMANDS.items() if c.startswith(p)]


def _ago(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    d = time.time() - ts
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _show_path(p) -> str:
    """Path relative to the working directory when inside it (keeps home paths out of the screen)."""
    p = Path(p).resolve()
    try:
        return "./" + p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(p)


def _md_escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


class CommandRouter:
    def __init__(self, engine, trash_dir: Optional[Path] = None, export_dir: Optional[Path] = None):
        self.e = engine
        self.trash_dir = Path(trash_dir or engine.settings.storage_dir / "trash")
        self.export_dir = Path(export_dir or engine.settings.storage_dir / "exports")
        self._handlers: Dict[str, Callable[[str], CommandResult]] = {
            "/help": self.help, "/new": self.new, "/sessions": self.sessions, "/switch": self.switch,
            "/rename": self.rename, "/delete": self.delete, "/history": self.history,
            "/documents": self.documents, "/sources": self.sources, "/memory": self.memory,
            "/model": self.model, "/web": self.web, "/settings": self.settings, "/theme": self.theme,
            "/clear": self.clear, "/export": self.export, "/copy": self.copy, "/quit": self.quit,
        }

    def run(self, line: str) -> CommandResult:
        line = line.strip()
        name, _, arg = line.partition(" ")
        name = ALIASES.get(name.lower(), name.lower())
        handler = self._handlers.get(name)
        if handler is None:
            close = [c for c in COMMANDS if c.startswith(name[:3])] if len(name) > 1 else []
            hint = f" Did you mean {', '.join(close)}?" if close else " Type /help for the list."
            return CommandResult(f"Unknown command `{name}`.{hint}", error=True)
        try:
            return handler(arg.strip())
        except (KeyError, ValueError) as exc:
            msg = exc.args[0] if exc.args else str(exc)
            return CommandResult(f"{msg}", error=True)

    # ------------------------------------------------------------------ general
    def help(self, arg: str) -> CommandResult:
        rows = "\n".join(f"| `{c}` | {_md_escape(d)} |" for c, d in COMMANDS.items())
        keys = ("| Key | Action |\n|---|---|\n"
                "| `Enter` | Send |\n| `Shift+Enter` / `Ctrl+J` | New line |\n"
                "| `Up` / `Down` | Input history (on the first / last line) |\n"
                "| `Tab` | Complete a command (`Up` / `Down` pick from the list, or click one) |\n"
                "| `Esc` | Cancel the running answer |\n"
                "| `PgUp` / `PgDn`, mouse wheel | Scroll the conversation |\n"
                "| `Ctrl+Home` / `Ctrl+End` | Jump to the top / back to the latest message |\n"
                "| `Ctrl+S` | Toggle the sources of the last answer |\n"
                "| `Ctrl+Y` | Copy the last answer |\n"
                "| `F2` | Cycle theme: dark → teal → light |\n| `Ctrl+L` | Clear the screen |\n"
                "| `Ctrl+C` twice | Quit (the first press also cancels a running answer) |\n"
                "| `Ctrl+Q` | Quit at once |\n\n"
                "Click a source to expand its full text, or one of your messages to edit and resend it.")
        return CommandResult(f"### Commands\n\n| Command | What it does |\n|---|---|\n{rows}\n\n### Keys\n\n{keys}")

    def quit(self, arg: str) -> CommandResult:
        return CommandResult(action="quit")

    def copy(self, arg: str) -> CommandResult:
        return CommandResult(action="copy")

    def theme(self, arg: str) -> CommandResult:
        if arg and arg not in ("dark", "teal", "light"):
            raise ValueError("Theme must be `dark`, `teal` or `light`.")
        return CommandResult(action="theme", data={"theme": arg or None})

    # ------------------------------------------------------------------ conversations
    def new(self, arg: str) -> CommandResult:
        conv = self.e.new_conversation(arg or "New conversation")
        return CommandResult(f"Started **{conv['title']}** (`{conv['id']}`).", action="reload_chat")

    def sessions(self, arg: str) -> CommandResult:
        convs = self.e.store.list()
        cur = self.e.current_conversation()["id"]
        lines = ["| # | | Title | Messages | Updated | Id |", "|---|---|---|---|---|---|"]
        for n, c in enumerate(convs, 1):
            mark = "●" if c["id"] == cur else ""
            lines.append(f"| {n} | {mark} | {_md_escape(c['title'])} | {c['message_count']} | "
                         f"{_ago(c['updated_at'])} | `{c['id']}` |")
        return CommandResult(f"### Conversations ({len(convs)})\n\n" + "\n".join(lines) +
                             "\n\n`/switch <#>` to open one, `/new` to start another.")

    def _resolve(self, ref: str) -> dict:
        if not ref:
            raise ValueError("Say which conversation: a number from /sessions, an id or a title.")
        if ref == "current":
            return self.e.current_conversation()
        conv = self.e.store.find(ref)
        if conv is None:
            raise KeyError(f"No conversation matches `{ref}`. See /sessions.")
        return conv

    def switch(self, arg: str) -> CommandResult:
        conv = self.e.switch_conversation(self._resolve(arg)["id"])
        return CommandResult(f"Switched to **{conv['title']}** ({conv['message_count']} messages).",
                             action="reload_chat")

    def rename(self, arg: str) -> CommandResult:
        if not arg:
            raise ValueError("Usage: /rename <new title>")
        cid = self.e.current_conversation()["id"]
        self.e.store.rename(cid, arg[:80])
        return CommandResult(f"Renamed to **{arg[:80]}**.", action="refresh")

    def delete(self, arg: str) -> CommandResult:
        conv = self._resolve(arg)
        now_conv = self.e.delete_conversation(conv["id"])
        return CommandResult(f"Deleted **{conv['title']}** and its memory. Now in **{now_conv['title']}**.",
                             action="reload_chat")

    def history(self, arg: str) -> CommandResult:
        n = int(arg) if arg.isdigit() else 20
        conv = self.e.current_conversation()
        msgs = self.e.store.messages(conv["id"], limit=n)
        if not msgs:
            return CommandResult("This conversation has no messages yet.")
        lines = [f"### History · {conv['title']} (last {len(msgs)})", ""]
        for m in msgs:
            who = "You" if m["role"] == "user" else "Assistant"
            when = datetime.fromtimestamp(m["created_at"]).strftime("%H:%M") if m.get("created_at") else ""
            text = " ".join(m["content"].split())
            lines.append(f"- **{who}** {when}: {text[:160]}{'…' if len(text) > 160 else ''}")
        return CommandResult("\n".join(lines))

    def clear(self, arg: str) -> CommandResult:
        if arg == "history":
            conv = self.e.current_conversation()
            self.e.store.clear_messages(conv["id"])
            return CommandResult(f"Cleared all messages, the summary and notes of **{conv['title']}**.",
                                 action="reload_chat")
        if arg:
            raise ValueError("Usage: /clear (screen only) or /clear history")
        return CommandResult(action="clear_screen")

    def export(self, arg: str) -> CommandResult:
        parts = arg.split(maxsplit=1)
        fmt = "md"
        if parts and parts[0] in ("md", "json"):
            fmt = parts.pop(0)
        conv = self.e.current_conversation()
        if parts:
            path = Path(parts[0]).expanduser()
        else:
            slug = "".join(ch if ch.isalnum() else "-" for ch in conv["title"].lower()).strip("-")[:40]
            path = self.export_dir / f"{slug or 'conversation'}-{datetime.now():%Y%m%d-%H%M%S}.{fmt}"
        out = self.e.store.export(conv["id"], path, fmt)
        return CommandResult(f"Exported **{conv['title']}** to `{out.resolve()}`.")

    # ------------------------------------------------------------------ documents
    def documents(self, arg: str) -> CommandResult:
        sub, _, rest = arg.partition(" ")
        if sub == "sync":
            return CommandResult("Syncing the data folder…", action="sync")
        if sub == "check":
            rep = self.e.index.integrity_check()
            if rep["ok"]:
                return CommandResult(f"Index is healthy: {rep['chunks']} chunks, {rep['vectors']} vectors, "
                                     "every file present, every chunk embedded.")
            return CommandResult("Index problems found:\n\n" + "\n".join(f"- {p}" for p in rep["problems"]) +
                                 "\n\nRun `/documents sync` to repair.", error=True)
        if sub in ("remove", "delete", "rm"):
            return self._remove_document(rest.strip())
        docs = self.e.index.documents()
        if sub == "failed":
            docs = [d for d in docs if d["status"] != "indexed"]
            if not docs:
                return CommandResult("No failed or skipped documents.")
        if sub and sub not in ("failed", "list"):
            raise ValueError("Usage: /documents [sync | check | failed | remove <file>]")
        if not docs:
            return CommandResult(f"No documents yet. Put PDF, TXT, MD, DOCX, CSV or XLSX files in "
                                 f"`{_show_path(self.e.settings.data_dir)}` and run `/documents sync`.")
        lines = ["| File | Type | Pages | Chunks | Size | Status | Indexed |", "|---|---|---|---|---|---|---|"]
        for d in docs:
            status = d["status"] if not d.get("error") else f"{d['status']}: {d['error'][:60]}"
            lines.append(f"| {_md_escape(d['filename'])} | {d['file_type']} | {d['pages'] or '-'} | "
                         f"{d['chunk_count']} | {d['size_bytes'] / 1024:.0f} KB | {_md_escape(status)} | "
                         f"{_ago(d.get('indexed_at'))} |")
        indexed = sum(1 for d in docs if d["status"] == "indexed")
        return CommandResult(f"### Documents ({indexed} indexed, {self.e.index.size} chunks)\n\n" +
                             "\n".join(lines) + f"\n\nFolder: `{_show_path(self.e.settings.data_dir)}`")

    def _remove_document(self, name: str) -> CommandResult:
        if not name:
            raise ValueError("Usage: /documents remove <file name>")
        row = next((d for d in self.e.index.documents() if d["filename"] == name or d["id"] == name), None)
        if row is None:
            raise KeyError(f"No document named `{name}`. See /documents.")
        moved = None
        src = Path(row["path"])
        if src.exists():  # safe delete: move to trash so it can be restored
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            moved = self.trash_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{src.name}"
            shutil.move(str(src), str(moved))
        self.e.index.delete_document(row["id"])
        where = f" The file was moved to `{moved}` (move it back and /documents sync to restore)." if moved else ""
        return CommandResult(f"Removed **{row['filename']}** from the index.{where}", action="refresh")

    # ------------------------------------------------------------------ sources
    def sources(self, arg: str) -> CommandResult:
        ans = self.e.last_answer
        if ans is None:
            msgs = [m for m in self.e.store.messages(self.e.current_conversation()["id"], limit=10)
                    if m["role"] == "assistant"]
            ctx = msgs[-1]["meta"].get("context", []) if msgs else []
            cited = {c["number"] for c in (msgs[-1]["meta"].get("citations", []) if msgs else [])}
        else:
            ctx = ans.context
            cited = {c["number"] for c in ans.citations}
        if not ctx:
            return CommandResult("No sources yet. Ask a question first.")
        if arg.isdigit():
            n = int(arg)
            c = next((c for c in ctx if c["number"] == n), None)
            if c is None:
                raise KeyError(f"No source [{n}]. The last answer used {len(ctx)}.")
            page = f", page {c['page']}" if c.get("page") else ""
            return CommandResult(f"### [{n}] {c['source']}{page}\n\n`chunk {c['chunk_id']}`  ·  "
                                 f"{self._scores(c)}\n\n> " + "\n> ".join(c["text"].splitlines()))
        lines = ["### Sources of the last answer", ""]
        for c in ctx:
            page = f" p.{c['page']}" if c.get("page") else ""
            mark = "cited" if c["number"] in cited else "context only"
            if c.get("kind") == "web":
                mark += "  ·  web"
            snippet = " ".join(c["text"].split())[:220]
            lines.append(f"**[{c['number']}] {c['source']}{page}**  ·  {mark}  ·  {self._scores(c)}  \n{snippet}…\n")
        lines.append("`/sources <n>` shows the full passage.")
        return CommandResult("\n".join(lines))

    @staticmethod
    def _scores(c: dict) -> str:
        parts = []
        if c.get("rerank_score") is not None:
            parts.append(f"rerank {c['rerank_score']:.2f}")
        if c.get("dense_rank") is not None:
            parts.append(f"dense #{c['dense_rank']}")
        if c.get("sparse_rank") is not None:
            parts.append(f"bm25 #{c['sparse_rank']}")
        return ", ".join(parts) or "no scores"

    # ------------------------------------------------------------------ memory
    def memory(self, arg: str) -> CommandResult:
        sub, _, rest = arg.partition(" ")
        conv = self.e.current_conversation()
        cid = conv["id"]
        store = self.e.store
        if sub == "add":
            here = rest.startswith("--here")
            text = rest[len("--here"):].strip() if here else rest.strip()
            if not text:
                raise ValueError("Usage: /memory add [--here] <text>")
            mid = store.add_memory(text, scope="conversation" if here else "long_term",
                                   cid=cid if here else None)
            scope = "this conversation" if here else "all conversations"
            return CommandResult(f"Saved note #{mid} for {scope}. Notes guide answers but are never cited as evidence.")
        if sub == "delete":
            if not rest.strip().isdigit():
                raise ValueError("Usage: /memory delete <note id>")
            ok = store.delete_memory(int(rest))
            return CommandResult(f"Deleted note #{rest}." if ok else f"No note #{rest}.", error=not ok)
        if sub == "clear":
            what = rest.strip() or "summary"
            if what == "summary":
                self.e.db.execute("DELETE FROM summaries WHERE conversation_id=?", (cid,))
                return CommandResult("Cleared this conversation's summary. Messages are kept.")
            if what == "notes":
                n = store.clear_memories("long_term")
                return CommandResult(f"Deleted {n} long-term note(s).")
            if what == "all":
                n = store.clear_memories()
                self.e.db.execute("DELETE FROM summaries")
                return CommandResult(f"Deleted {n} note(s) and every conversation summary. Messages are kept.")
            raise ValueError("Usage: /memory clear [summary | notes | all]")
        if sub == "export":
            path = self.export_dir / f"memory-{datetime.now():%Y%m%d-%H%M%S}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._memory_md(conv), encoding="utf-8")
            return CommandResult(f"Exported memory to `{path.resolve()}`.")
        if sub:
            raise ValueError("Usage: /memory [add [--here] <text> | delete <id> | clear [summary|notes|all] | export]")
        return CommandResult(self._memory_md(conv))

    def _memory_md(self, conv: dict) -> str:
        cid = conv["id"]
        store, mem = self.e.store, self.e.memory
        msgs = store.messages(cid)
        _, stats = mem.build_context(cid, msgs[-1]["content"] if msgs else "")
        summary = store.latest_summary(cid)
        notes = store.memories(cid)
        cited = mem.cited_documents(msgs)
        lines = [f"### Memory · {conv['title']}", "",
                 "Memory shapes how questions are understood. It is **never used as evidence**: "
                 "answers cite only document passages.", "",
                 f"**Short-term**: {stats['short_term_messages']} of {len(msgs)} messages fit the "
                 f"{mem.short_term_budget}-token window ({stats['memory_tokens']} tokens of memory context in total).", ""]
        if summary:
            lines += [f"**Summary** (model-generated by {summary['produced_by']}, covers messages up to "
                      f"#{summary['upto_message_id']}, may be imperfect):", "", f"> {summary['content']}", ""]
        else:
            n_more = max(0, mem.summarize_after - len(msgs))
            lines += [f"**Summary**: none yet (created after {mem.summarize_after} messages"
                      f"{f', {n_more} to go' if n_more else ''}).", ""]
        lines.append("**Documents discussed**: " + (", ".join(cited) if cited else "none yet"))
        lines.append("")
        if notes:
            lines.append("**Notes**:")
            for n in notes:
                scope = "all conversations" if n["scope"] == "long_term" else "this conversation"
                lines.append(f"- #{n['id']} {n['content']}  _({scope})_")
        else:
            lines.append("**Notes**: none. Add one with `/memory add <text>`.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ model / settings
    def model(self, arg: str) -> CommandResult:
        llm = self.e.llm
        parts = arg.split()
        if parts:
            prov = parts[0].lower()
            if prov not in llm.order:
                raise KeyError(f"Unknown provider `{prov}`. Options: {', '.join(llm.order)}.")
            if prov not in llm.configured():
                raise ValueError(f"`{prov}` has no API key. Add it to `.env` (see `.env.example`) and restart.")
            llm.preferred = prov
            self.e.db.set_state("preferred_provider", prov)
            msg = f"Answers now go to **{prov}**"
            if len(parts) > 1:
                llm.role_models["generation"] = f"{prov}:{parts[1]}"
                self.e.db.set_state("generation_model", f"{prov}:{parts[1]}")
                msg += f" with model `{parts[1]}`"
            else:
                llm.role_models.pop("generation", None)
                self.e.db.delete_state("generation_model")
            fb = "on" if llm.allow_fallback else "off"
            return CommandResult(msg + f". Fallback to other providers is {fb} and is always shown when it happens.",
                                 action="refresh")
        lines = ["| Provider | Key | Generation | Rewrite | Summary | |", "|---|---|---|---|---|---|"]
        for d in llm.describe():
            m = d["models"]
            lines.append(f"| {d['provider']} | {'yes' if d['configured'] else 'no'} | {m.get('generation') or '-'} | "
                         f"{m.get('rewrite') or '-'} | {m.get('summarization') or '-'} | "
                         f"{'● primary' if d['primary'] else ''} |")
        chain = " → ".join(llm.chain("generation")) or "none (no API keys found)"
        return CommandResult("### Models\n\n" + "\n".join(lines) +
                             f"\n\nFallback order for answers: **{chain}**. "
                             "`/model <provider> [model]` changes the primary.")

    def web(self, arg: str) -> CommandResult:
        e = self.e
        if arg.lower() in ("on", "off"):
            if arg.lower() == "on" and not e.web.configured:
                raise ValueError("No Tavily key. Add `TAVILY_API_KEY=...` to `.env` and restart.")
            e.set_web_search(arg.lower() == "on")
            return CommandResult(f"Web search is **{arg.lower()}**." + (
                " The web is searched when your documents don't answer."
                if arg.lower() == "on" else " Answers use your documents only."), action="refresh")
        if arg:
            if not e.web_available:
                raise ValueError("Web search is unavailable: " + (
                    "turn it on with `/web on`." if e.web.configured else "add `TAVILY_API_KEY` to `.env`."))
            return CommandResult(action="ask", data={"question": arg, "force_web": True})
        state = e.status()["web_search"]
        s = e.settings
        lines = ["### Web search", "",
                 f"Status: **{state}**" + ("  (set `TAVILY_API_KEY` in `.env`)" if state == "no key" else ""),
                 f"Provider: Tavily · depth `{s.web_search_depth}` · up to {s.web_max_results} results kept "
                 f"per search · up to {s.web_max_calls} searches per answer · min relevance "
                 f"{s.web_min_relevance:g}", "",
                 "When it is on, the web is a fallback: after hybrid retrieval and reranking, if the best "
                 f"document passage scores under {s.web_fallback_score:g} (`WEB_FALLBACK_SCORE`), the question is searched on "
                 "the web. The model can also call a `web_search` tool when it needs current information.",
                 "",
                 "Every web result is checked before the model sees it: the URL must be a real public "
                 "http(s) page not on the blocklist, duplicates (same page or near-identical text) are "
                 "dropped, and the cross-encoder must rate it relevant to the question. Kept results are "
                 "cited like documents, with the page URL as the source.", "",
                 "`/web on` · `/web off` · `/web <question>` searches the web for that question."]
        return CommandResult("\n".join(lines))

    def settings(self, arg: str) -> CommandResult:
        if arg == "reset":
            self.e.reset_settings()
            return CommandResult("Retrieval settings reset to the values from `.env`.", action="refresh")
        if arg:
            key, _, value = arg.partition(" ")
            if not value:
                raise ValueError("Usage: /settings <key> <value>")
            return CommandResult(f"Set {self.e.update_setting(key, value.strip())}.", action="refresh")
        o = self.e.opts
        s = self.e.settings
        rows = [(k, getattr(o, k)) for k in self.e.TUNABLE]
        lines = ["| Setting | Value |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in rows]
        fixed = [("context_token_budget", s.context_token_budget), ("no_answer_score", s.no_answer_score),
                 ("weak_evidence_score", s.weak_evidence_score), ("chunk_size", s.chunk_size),
                 ("embedding_model", s.embedding_model), ("reranker_model", s.reranker_model)]
        lines2 = ["| From .env | Value |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in fixed]
        return CommandResult("### Retrieval settings\n\n" + "\n".join(lines) +
                             "\n\n`/settings <key> <value>` changes one (saved), `/settings reset` restores.\n\n" +
                             "\n".join(lines2))


def answer_footer(ans) -> str:
    """One line of real numbers under an answer."""
    parts = []
    if ans.llm.get("provider"):
        parts.append(f"{ans.llm['provider']} · {ans.llm.get('model')}")
    parts.append(f"{ans.total_ms / 1000:.1f}s")
    pt, ct = ans.llm.get("prompt_tokens"), ans.llm.get("completion_tokens")
    if pt or ct:
        est = "~" if ans.llm.get("tokens_estimated") else ""
        parts.append(f"{est}{(pt or 0) + (ct or 0):,} tokens")
    if ans.mode == "llm" and ans.citations:
        parts.append(f"support {ans.citation_support:.0%}")
    r = ans.retrieval or {}
    if r.get("candidates"):
        parts.append(f"{r.get('returned', len(ans.context))}/{r['candidates']} chunks")
    web = getattr(ans, "web", None) or []
    if web:
        n = sum(w.get("results", 0) for w in web)
        got = sum(w.get("received", 0) for w in web)
        parts.append(f"web: {len(web)} search{'es' if len(web) > 1 else ''}, {n} of {got} result"
                     f"{'s' if got != 1 else ''} kept")
    if ans.llm.get("fallback_used"):
        parts.append(f"fallback: {ans.llm.get('fallback_reason')}")
    return "  ·  ".join(parts)


__all__ = ["COMMANDS", "CommandResult", "CommandRouter", "suggestions", "answer_footer"]
