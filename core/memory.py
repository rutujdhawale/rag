"""
core/memory.py

Conversation store and memory layers, persisted in SQLite.

Layers:
* short-term  - the most recent turns of the current conversation, packed
                into a token budget;
* session     - a rolling, model-generated summary of older turns (always
                labelled as a summary, never treated as evidence);
* history     - older messages of the *same* conversation retrieved by
                relevance to the current question (BM25), instead of sending
                everything;
* long-term   - notes the user saved with /memory add (global, or scoped to one conversation with --here; user-authored);
* document    - which documents were cited earlier in this conversation.

Every query is scoped to one conversation id, so nothing leaks between
conversations.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from core.textutil import count_tokens, tokenize
from storage.db import Database, now

logger = logging.getLogger(__name__)


class ConversationStore:
    def __init__(self, db: Database):
        self.db = db

    # -- conversations -------------------------------------------------------------
    def create(self, title: str = "New conversation") -> dict:
        cid = uuid.uuid4().hex[:12]
        ts = now()
        self.db.execute("INSERT INTO conversations(id, title, created_at, updated_at) VALUES(?,?,?,?)",
                        (cid, title, ts, ts))
        return self.get(cid)

    def get(self, cid: str) -> Optional[dict]:
        row = self.db.query_one(
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS message_count"
            " FROM conversations c WHERE c.id=?", (cid,))
        return dict(row) if row else None

    def find(self, ref: str) -> Optional[dict]:
        """Resolve an id, id prefix, list position (1-based) or exact title."""
        ref = ref.strip()
        convs = self.list()
        if ref.isdigit() and 1 <= int(ref) <= len(convs):
            return convs[int(ref) - 1]
        for c in convs:
            if c["id"] == ref or c["id"].startswith(ref) or c["title"].lower() == ref.lower():
                return c
        return None

    def list(self) -> List[dict]:
        rows = self.db.query(
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS message_count"
            " FROM conversations c ORDER BY c.updated_at DESC")
        return [dict(r) for r in rows]

    def rename(self, cid: str, title: str) -> bool:
        cur = self.db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?",
                              (title.strip()[:80], now(), cid))
        return (cur.rowcount or 0) > 0

    def delete(self, cid: str) -> bool:
        cur = self.db.execute("DELETE FROM conversations WHERE id=?", (cid,))
        return (cur.rowcount or 0) > 0

    def clear_messages(self, cid: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
            conn.execute("DELETE FROM summaries WHERE conversation_id=?", (cid,))
            conn.execute("DELETE FROM memories WHERE conversation_id=?", (cid,))

    # -- messages -------------------------------------------------------------------
    def add_exchange(self, cid: str, question: str, answer: str, meta: dict) -> tuple[int, int]:
        """Persist a user question and the assistant answer atomically."""
        ts = now()
        with self.db.transaction() as conn:
            u = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at, tokens, meta)"
                " VALUES(?,?,?,?,?,?)", (cid, "user", question, ts, count_tokens(question), "{}")).lastrowid
            a = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at, tokens, meta)"
                " VALUES(?,?,?,?,?,?)",
                (cid, "assistant", answer, ts, count_tokens(answer), json.dumps(meta, default=str))).lastrowid
            row = conn.execute("SELECT title, (SELECT COUNT(*) FROM messages WHERE conversation_id=?)"
                               " FROM conversations WHERE id=?", (cid, cid)).fetchone()
            title = row[0] if row else ""
            if row and row[1] <= 2 and title in ("New conversation", ""):
                title = auto_title(question)
            conn.execute("UPDATE conversations SET updated_at=?, title=? WHERE id=?", (ts, title, cid))
        return u, a

    def add_message(self, cid: str, role: str, content: str, meta: Optional[dict] = None) -> int:
        with self.db.transaction() as conn:
            mid = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at, tokens, meta)"
                " VALUES(?,?,?,?,?,?)",
                (cid, role, content, now(), count_tokens(content), json.dumps(meta or {}, default=str))).lastrowid
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), cid))
        return mid

    def messages(self, cid: str, limit: Optional[int] = None) -> List[dict]:
        if limit:
            rows = self.db.query("SELECT * FROM (SELECT * FROM messages WHERE conversation_id=?"
                                 " ORDER BY id DESC LIMIT ?) ORDER BY id", (cid, limit))
        else:
            rows = self.db.query("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (cid,))
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d.get("meta") or "{}")
            out.append(d)
        return out

    def delete_message(self, cid: str, message_id: int) -> bool:
        cur = self.db.execute("DELETE FROM messages WHERE conversation_id=? AND id=?", (cid, message_id))
        return (cur.rowcount or 0) > 0

    # -- summaries --------------------------------------------------------------------
    def latest_summary(self, cid: str) -> Optional[dict]:
        row = self.db.query_one("SELECT * FROM summaries WHERE conversation_id=?"
                                " ORDER BY upto_message_id DESC LIMIT 1", (cid,))
        return dict(row) if row else None

    def add_summary(self, cid: str, upto_message_id: int, content: str, produced_by: str) -> None:
        self.db.execute("INSERT INTO summaries(conversation_id, upto_message_id, content, produced_by,"
                        " created_at) VALUES(?,?,?,?,?)", (cid, upto_message_id, content, produced_by, now()))

    # -- memories ---------------------------------------------------------------------
    def add_memory(self, content: str, scope: str = "long_term", cid: Optional[str] = None,
                   source: str = "user") -> int:
        cur = self.db.execute("INSERT INTO memories(scope, conversation_id, content, source, created_at)"
                              " VALUES(?,?,?,?,?)", (scope, cid, content.strip(), source, now()))
        return cur.lastrowid

    def memories(self, cid: Optional[str] = None) -> List[dict]:
        rows = self.db.query("SELECT * FROM memories WHERE scope='long_term' OR conversation_id=?"
                             " ORDER BY id", (cid,))
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return (cur.rowcount or 0) > 0

    def clear_memories(self, scope: Optional[str] = None) -> int:
        if scope:
            cur = self.db.execute("DELETE FROM memories WHERE scope=?", (scope,))
        else:
            cur = self.db.execute("DELETE FROM memories")
        return cur.rowcount or 0

    # -- export / migration ------------------------------------------------------------
    def export(self, cid: str, path: Path, fmt: str = "md") -> Path:
        conv = self.get(cid)
        if conv is None:
            raise KeyError(cid)
        msgs = self.messages(cid)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        if fmt == "json":
            tmp.write_text(json.dumps({"conversation": conv, "messages": msgs,
                                       "summary": self.latest_summary(cid)}, indent=2, default=str),
                           encoding="utf-8")
        else:
            lines = [f"# {conv['title']}", "",
                     f"_Exported {datetime.now():%Y-%m-%d %H:%M}, {len(msgs)} messages_", ""]
            for m in msgs:
                lines.append(f"## {'You' if m['role'] == 'user' else 'Assistant'}")
                lines.append("")
                lines.append(m["content"])
                cites = m["meta"].get("citations") or []
                if cites:
                    lines.append("")
                    lines.append("Sources:")
                    for c in cites:
                        page = f", page {c['page']}" if c.get("page") else ""
                        lines.append(f"- [{c['number']}] {c['source']}{page} (chunk {c['chunk_id']})")
                lines.append("")
            tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.replace(path)
        return path

    def migrate_json(self, folder: Path) -> int:
        """Import legacy JSON conversations once. Returns number imported."""
        folder = Path(folder)
        if not folder.exists() or self.db.get_state("json_migrated"):
            return 0
        n = 0
        for f in sorted(folder.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                cid = str(data.get("id") or f.stem)[:36]
                if self.get(cid):
                    continue
                created = _parse_ts(data.get("created_at"))
                with self.db.transaction() as conn:
                    conn.execute("INSERT INTO conversations(id, title, created_at, updated_at) VALUES(?,?,?,?)",
                                 (cid, data.get("title") or "Imported conversation", created,
                                  _parse_ts(data.get("updated_at")) or created))
                    for m in data.get("messages", []):
                        role = m.get("role", "user")
                        if role not in ("user", "assistant", "system"):
                            continue
                        content = m.get("content", "")
                        conn.execute("INSERT INTO messages(conversation_id, role, content, created_at, tokens, meta)"
                                     " VALUES(?,?,?,?,?,?)", (cid, role, content, _parse_ts(m.get("timestamp")) or created,
                                                              count_tokens(content), json.dumps({"imported": True})))
                n += 1
            except Exception:
                logger.exception("could not import %s", f.name)
        self.db.set_state("json_migrated", True)
        return n


def _parse_ts(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            pass
    return now()


def auto_title(question: str, max_len: int = 48) -> str:
    q = " ".join(question.strip().split())
    q = q[0].upper() + q[1:] if q else "New conversation"
    return q if len(q) <= max_len else q[: max_len - 1].rsplit(" ", 1)[0] + "…"


SUMMARY_PROMPT = """Summarize this conversation between a user and a document research assistant.
Keep: the topics asked about, key conclusions, named documents, and open questions.
Do not add facts. 120 words maximum.

{previous}Conversation:
{turns}

Summary:"""


class MemoryManager:
    def __init__(self, store: ConversationStore, short_term_budget: int = 1200,
                 summarize_after: int = 12, history_k: int = 3):
        self.store = store
        self.short_term_budget = short_term_budget
        self.summarize_after = summarize_after
        self.history_k = history_k

    def recent_turns(self, cid: str, max_messages: int = 6) -> List[dict]:
        msgs = self.store.messages(cid, limit=max_messages)
        return [{"role": m["role"], "content": m["content"]} for m in msgs]

    def build_context(self, cid: str, question: str) -> tuple[str, dict]:
        """Return (context_text, stats). Context is clearly labelled and never evidence."""
        msgs = self.store.messages(cid)
        stats = {"short_term_messages": 0, "history_hits": 0, "summary": False, "long_term": 0,
                 "memory_tokens": 0}
        if not msgs and not self.store.memories(cid):
            return "", stats
        # short-term window, newest first, within budget
        window, used = [], 0
        for m in reversed(msgs):
            cost = count_tokens(m["content"][:1500]) + 4
            if used + cost > self.short_term_budget and window:
                break
            window.insert(0, m)
            used += cost
        window_ids = {m["id"] for m in window}
        sections = []
        summary = self.store.latest_summary(cid)
        if summary and any(m["id"] <= summary["upto_message_id"] for m in msgs if m["id"] not in window_ids):
            sections.append("Summary of earlier conversation (model-generated, may be imperfect):\n"
                            + summary["content"])
            stats["summary"] = True
        older = [m for m in msgs if m["id"] not in window_ids]
        hits = self._relevant_history(older, question)
        if hits:
            sections.append("Relevant earlier messages:\n" + "\n".join(
                f"- {m['role']}: {m['content'][:300]}" for m in hits))
            stats["history_hits"] = len(hits)
        if window:
            sections.append("Recent conversation:\n" + "\n".join(
                f"{m['role']}: {m['content'][:1500]}" for m in window))
            stats["short_term_messages"] = len(window)
        cited = self.cited_documents(msgs)
        if cited:
            sections.append("Documents cited earlier in this conversation: " + ", ".join(cited))
        notes = self.store.memories(cid)
        if notes:
            sections.append("Notes the user asked to remember:\n" + "\n".join(f"- {n['content']}" for n in notes))
            stats["long_term"] = len(notes)
        text = "\n\n".join(sections)
        stats["memory_tokens"] = count_tokens(text)
        return text, stats

    def _relevant_history(self, older: List[dict], question: str) -> List[dict]:
        if not older or self.history_k <= 0:
            return []
        q = set(tokenize(question))
        if not q:
            return []
        scored = []
        for m in older:
            toks = set(tokenize(m["content"]))
            overlap = len(q & toks) / len(q)
            if overlap >= 0.34:
                scored.append((overlap, m["id"], m))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return sorted((m for _, _, m in scored[: self.history_k]), key=lambda m: m["id"])

    @staticmethod
    def cited_documents(msgs: List[dict]) -> List[str]:
        seen = []
        for m in msgs:
            for c in (m.get("meta") or {}).get("citations", []) or []:
                if c.get("source") and c["source"] not in seen:
                    seen.append(c["source"])
        return seen[-5:]

    def needs_summary(self, cid: str, keep_recent: int = 4) -> bool:
        """True when enough messages older than the recent window are not yet summarized."""
        msgs = self.store.messages(cid)
        last = self.store.latest_summary(cid)
        upto = last["upto_message_id"] if last else 0
        older = msgs[:-keep_recent] if keep_recent else msgs
        pending = [m for m in older if m["id"] > upto]
        return len(pending) >= max(2, self.summarize_after - keep_recent)

    def summarize(self, cid: str, llm, keep_recent: int = 4) -> Optional[str]:
        """Compress all but the most recent turns into a rolling summary."""
        msgs = self.store.messages(cid)
        if len(msgs) <= keep_recent:
            return None
        to_sum = msgs[:-keep_recent]
        last = self.store.latest_summary(cid)
        if last:
            to_sum = [m for m in to_sum if m["id"] > last["upto_message_id"]]
        if not to_sum:
            return None
        prev = f"Previous summary:\n{last['content']}\n\n" if last else ""
        turns = "\n".join(f"{m['role']}: {m['content'][:800]}" for m in to_sum)
        res = llm.complete("summarization", [{"role": "user", "content": SUMMARY_PROMPT.format(
            previous=prev, turns=turns)}])
        self.store.add_summary(cid, to_sum[-1]["id"], res.text.strip(), f"{res.provider}/{res.model}")
        return res.text.strip()
