"""Slash commands against a real RAGEngine (fake models): conversations, history, documents
(safe removal), sources, memory, model, settings and export."""

import json

import pytest

from tests.fakes import FakeLLM
from tests.test_core_engine import make_engine
from ui.commands import COMMANDS, CommandRouter, answer_footer, suggestions


@pytest.fixture
def setup(tmp_path):
    e = make_engine(tmp_path, FakeLLM(answers=["TCP retransmits lost packets [1].", "UDP does not [1]."]))
    return e, CommandRouter(e)


def test_every_documented_command_has_a_handler(setup):
    e, r = setup
    required = {"/help", "/new", "/sessions", "/switch", "/history", "/documents", "/sources",
                "/memory", "/model", "/settings", "/clear", "/export", "/quit"}
    assert required <= set(COMMANDS)
    for c in COMMANDS:
        assert c in r._handlers
    assert "/help" in r.run("/help").text and r.run("/quit").action == "quit"


def test_unknown_command_and_suggestions(setup):
    _, r = setup
    res = r.run("/sesions")
    assert res.error and "/sessions" in res.text
    assert [c for c, _ in suggestions("/se")] == ["/sessions", "/settings"]
    assert suggestions("hello") == []


def test_conversation_lifecycle(setup):
    e, r = setup
    first = e.current_conversation()["id"]
    e.ask("Does TCP retransmit lost packets?")
    res = r.run("/new Networking notes")
    assert res.action == "reload_chat" and e.current_conversation()["title"] == "Networking notes"
    listing = r.run("/sessions").text
    assert "Networking notes" in listing and first in listing
    assert r.run("/switch " + first).action == "reload_chat"
    assert e.current_conversation()["id"] == first
    hist = r.run("/history").text
    assert "TCP" in hist and "**You**" in hist
    r.run("/rename TCP chat")
    assert e.current_conversation()["title"] == "TCP chat"
    assert r.run("/switch nope-nothing").error
    assert r.run("/delete").error  # needs an explicit target
    r.run("/delete current")
    assert e.store.get(first) is None


def test_clear_history_only_touches_current_conversation(setup):
    e, r = setup
    a = e.current_conversation()["id"]
    e.ask("Does TCP retransmit lost packets?")
    b = e.new_conversation("other")["id"]
    e.ask("Is UDP connectionless?", b)
    e.switch_conversation(a)
    assert r.run("/clear").action == "clear_screen"
    assert r.run("/clear history").action == "reload_chat"
    assert e.store.messages(a) == [] and len(e.store.messages(b)) == 2


def test_export_md_and_json(setup, tmp_path):
    e, r = setup
    e.ask("Does TCP retransmit lost packets?")
    out = tmp_path / "conv.json"
    assert not r.run(f"/export json {out}").error
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["messages"]) == 2
    res = r.run("/export")
    assert ".md" in res.text and list((e.settings.storage_dir / "exports").glob("*.md"))


def test_documents_list_check_and_safe_remove(setup):
    e, r = setup
    listing = r.run("/documents").text
    assert "tcp.txt" in listing and "udp.md" in listing
    assert "healthy" in r.run("/documents check").text
    assert r.run("/documents sync").action == "sync"
    assert r.run("/documents remove missing.pdf").error
    res = r.run("/documents remove udp.md")
    assert not res.error and "trash" in res.text
    assert not (e.settings.data_dir / "udp.md").exists()
    assert list((e.settings.storage_dir / "trash").glob("*udp.md"))
    assert all(d["filename"] != "udp.md" for d in e.index.documents())
    assert all(c.source != "udp.md" for c in e.index.chunks)
    assert e.index.integrity_check()["ok"]


def test_sources_after_answer(setup):
    e, r = setup
    assert "No sources" in r.run("/sources").text
    e.ask("Does TCP retransmit lost packets?")
    listing = r.run("/sources").text
    assert "[1]" in listing and "cited" in listing
    assert "retransmit" in r.run("/sources 1").text
    assert r.run("/sources 99").error


def test_memory_commands_never_leak_between_conversations(setup):
    e, r = setup
    a = e.current_conversation()["id"]
    assert "Saved note" in r.run("/memory add --here only for A").text
    r.run("/memory add I prefer short answers")
    shown = r.run("/memory").text
    assert "only for A" in shown and "short answers" in shown and "never used as evidence" in shown
    e.new_conversation("B")
    shown_b = r.run("/memory").text
    assert "only for A" not in shown_b and "short answers" in shown_b
    note_id = e.store.memories(None)[0]["id"]
    assert "Deleted" in r.run(f"/memory delete {note_id}").text
    assert r.run("/memory delete 99999").error
    assert "Exported" in r.run("/memory export").text
    assert "0 long-term" in r.run("/memory clear notes").text or e.store.memories(None) == []
    e.switch_conversation(a)
    assert "Deleted" in r.run("/memory clear all").text
    assert e.store.memories(a) == []


def test_model_and_settings(setup):
    e, r = setup
    assert "fake" in r.run("/model").text
    assert r.run("/model nosuch").error
    assert r.run("/model spare").error  # no key configured
    res = r.run("/model fake bigger-model")
    assert not res.error and e.llm.preferred == "fake"
    assert e.db.get_state("generation_model") == "fake:bigger-model"
    r.run("/model fake")
    assert e.db.get_state("generation_model") is None
    assert "top_k" in r.run("/settings").text
    assert not r.run("/settings top_k 3").error and e.opts.top_k == 3
    assert r.run("/settings rerank_weight 4").error
    assert r.run("/settings nonsense 1").error
    r.run("/settings reset")
    assert e.opts.top_k == e.settings.top_k


def test_answer_footer_shows_real_numbers(setup):
    e, _ = setup
    a = e.ask("Does TCP retransmit lost packets?")
    f = answer_footer(a)
    assert "fake · fake-model" in f and "tokens" in f and "s" in f


def test_web_command_status_toggle_and_ask(setup):
    from tests.test_websearch import CountingSearch

    e, r = setup
    res = r.run("/web")
    assert "no key" in res.text
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        r._handlers["/web"]("on")
    e.web = CountingSearch()
    assert r.run("/web on").action == "refresh" and e.web_available
    assert "fallback" in r.run("/web").text and "relevant" in r.run("/web").text
    ask = r.run("/web latest python release")
    assert ask.action == "ask" and ask.data == {"question": "latest python release", "force_web": True}
    r.run("/web off")
    assert not e.web_available and e.status()["web_search"] == "off"
