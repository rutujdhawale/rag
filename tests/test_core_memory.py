"""SQLite storage, conversations, isolation, summaries, notes, export, migration, config."""

import json

import pytest

from core.config import ConfigError, Settings
from core.memory import ConversationStore, MemoryManager, auto_title
from storage.db import Database
from tests.fakes import FakeLLM


@pytest.fixture
def store(tmp_path):
    return ConversationStore(Database(tmp_path / "m.db"))


def test_conversation_crud(store):
    a = store.create()
    b = store.create("Second")
    assert {c["id"] for c in store.list()} == {a["id"], b["id"]}
    assert store.rename(a["id"], "Networking")
    assert store.get(a["id"])["title"] == "Networking"
    assert store.find("Networking")["id"] == a["id"]
    assert store.find(a["id"][:5])["id"] == a["id"]
    assert store.delete(b["id"]) and store.get(b["id"]) is None


def test_exchange_is_atomic_and_autotitles(store):
    c = store.create()
    store.add_exchange(c["id"], "what is tcp and why is it reliable", "TCP is reliable [1].",
                       {"citations": [{"number": 1, "source": "net.pdf", "page": 3, "chunk_id": "x:1"}]})
    msgs = store.messages(c["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["meta"]["citations"][0]["source"] == "net.pdf"
    assert store.get(c["id"])["title"].startswith("What is tcp")


def test_delete_conversation_cascades(store):
    c = store.create()
    store.add_exchange(c["id"], "q", "a", {})
    store.add_summary(c["id"], 2, "s", "fake")
    store.add_memory("note", scope="conversation", cid=c["id"])
    store.delete(c["id"])
    db = store.db
    assert db.query_one("SELECT COUNT(*) n FROM messages")["n"] == 0


def test_conversations_are_isolated(store):
    mm = MemoryManager(store)
    a, b = store.create(), store.create()
    store.add_exchange(a["id"], "secret project falcon budget", "It is 5 million.", {})
    store.add_memory("only for A", scope="conversation", cid=a["id"])
    text_b, stats_b = mm.build_context(b["id"], "falcon budget")
    assert "falcon" not in text_b.lower() and "only for A" not in text_b
    text_a, _ = mm.build_context(a["id"], "falcon budget")
    assert "falcon" in text_a.lower() and "only for A" in text_a


def test_long_term_memory_shared_and_clearable(store):
    mm = MemoryManager(store)
    a, b = store.create(), store.create()
    mid = store.add_memory("I prefer short answers")
    assert "short answers" in mm.build_context(b["id"], "x")[0]
    assert store.delete_memory(mid)
    assert store.memories(a["id"]) == []


def test_short_term_window_and_relevant_history(store):
    mm = MemoryManager(store, short_term_budget=60, history_k=2)
    c = store.create()
    store.add_exchange(c["id"], "explain the kerberos ticket granting protocol", "Kerberos uses tickets [1].", {})
    for i in range(6):
        store.add_exchange(c["id"], f"unrelated filler question number {i} " * 3, "filler answer " * 5, {})
    text, stats = mm.build_context(c["id"], "kerberos ticket lifetime")
    assert stats["history_hits"] >= 1 and "kerberos" in text.lower()
    assert stats["short_term_messages"] < 14


def test_summary_is_labelled_and_not_evidence(store):
    mm = MemoryManager(store, short_term_budget=40, summarize_after=4)
    c = store.create()
    for i in range(4):
        store.add_exchange(c["id"], f"question {i} about routing tables " * 2, f"answer {i} " * 10, {})
    assert mm.needs_summary(c["id"])
    out = mm.summarize(c["id"], FakeLLM())
    assert out and store.latest_summary(c["id"])["produced_by"] == "fake/fake-model"
    text, stats = mm.build_context(c["id"], "routing")
    assert stats["summary"] and "model-generated" in text
    assert not mm.needs_summary(c["id"])


def test_export_md_and_json(store, tmp_path):
    c = store.create("Export me")
    store.add_exchange(c["id"], "q?", "a [1]", {"citations": [{"number": 1, "source": "s.pdf", "page": 2,
                                                                "chunk_id": "d:00001"}]})
    md = store.export(c["id"], tmp_path / "out" / "c.md")
    body = md.read_text(encoding="utf-8")
    assert "# Export me" in body and "s.pdf, page 2" in body
    js = json.loads(store.export(c["id"], tmp_path / "c.json", "json").read_text(encoding="utf-8"))
    assert len(js["messages"]) == 2


def test_json_migration_runs_once(store, tmp_path):
    folder = tmp_path / "conversations"
    folder.mkdir()
    (folder / "abc.json").write_text(json.dumps({
        "id": "abc", "title": "Old chat", "created_at": "2025-01-01T10:00:00",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}),
        encoding="utf-8")
    assert store.migrate_json(folder) == 1
    assert store.get("abc")["message_count"] == 2
    assert store.migrate_json(folder) == 0


def test_app_state_and_integrity(tmp_path):
    db = Database(tmp_path / "s.db")
    db.set_state("k", {"a": [1, 2]})
    assert db.get_state("k") == {"a": [1, 2]}
    db.delete_state("k")
    assert db.get_state("k", "d") == "d"
    assert db.integrity_check() == "ok"


def test_nested_transaction_rolls_back(tmp_path):
    db = Database(tmp_path / "s.db")
    s = ConversationStore(db)
    c = s.create()
    with pytest.raises(RuntimeError):
        with db.transaction() as conn:
            conn.execute("INSERT INTO messages(conversation_id, role, content, created_at) VALUES(?,?,?,?)",
                         (c["id"], "user", "x", 0))
            raise RuntimeError("boom")
    assert s.messages(c["id"]) == []


def test_auto_title():
    assert auto_title("  hello   world ") == "Hello world"
    assert len(auto_title("word " * 40)) <= 48


def test_settings_validation(monkeypatch):
    monkeypatch.setenv("FUSION_METHOD", "magic")
    with pytest.raises(ConfigError, match="FUSION_METHOD"):
        Settings.from_env()
    monkeypatch.setenv("FUSION_METHOD", "weighted")
    monkeypatch.setenv("CHUNK_OVERLAP", "5000")
    with pytest.raises(ConfigError, match="CHUNK_OVERLAP"):
        Settings.from_env()
    monkeypatch.delenv("CHUNK_OVERLAP")
    monkeypatch.setenv("RETRIEVER_TOP_K", "abc")
    with pytest.raises(ConfigError):
        Settings.from_env()
    monkeypatch.delenv("RETRIEVER_TOP_K")
    assert Settings.from_env().fusion == "weighted"
