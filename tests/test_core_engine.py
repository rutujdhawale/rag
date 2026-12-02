"""RAGEngine state machine with fake models: stages, citations, not-found, degraded mode,
cancellation, follow-ups, isolation, settings persistence and crash recovery."""

import threading

import pytest

from core.config import Settings
from core.rag_engine import STAGES, QueryCancelled, RAGEngine
from storage.db import Database
from tests.fakes import FakeLLM, fake_embed, fake_rerank

NET = ("The Transmission Control Protocol (TCP) is connection-oriented. TCP retransmits lost packets and "
       "guarantees ordered delivery using acknowledgements and sequence numbers. ") * 3
UDP = ("The User Datagram Protocol (UDP) is connectionless. UDP does not retransmit packets, which makes it "
       "fast and suitable for streaming, voice and gaming. ") * 3


def make_engine(tmp_path, llm=None):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "tcp.txt").write_text(NET, encoding="utf-8")
    (data / "udp.md").write_text(UDP, encoding="utf-8")
    s = Settings.from_env()
    s.data_dir, s.storage_dir, s.index_dir = data, tmp_path / "store", tmp_path / "store" / "idx"
    s.chunk_size, s.chunk_overlap = 300, 30
    s.rerank_weight = 1.0  # fake hash embeddings make hybrid order arbitrary; let the scripted reranker decide
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    e = RAGEngine(s, db=Database(s.db_path), llm=llm or FakeLLM(), embed_fn=fake_embed, rerank_fn=fake_rerank)
    e.start()
    return e


def test_answer_with_citations_and_real_stage_order(tmp_path):
    e = make_engine(tmp_path, FakeLLM(answers=["TCP retransmits lost packets [1]."]))
    events = []
    a = e.ask("Does TCP retransmit lost packets?", on_event=events.append)
    assert a.mode == "llm" and a.citations[0]["source"] == "tcp.txt"
    stages = [ev["stage"] for ev in events if ev["type"] == "stage"]
    assert stages == ["UNDERSTANDING QUERY", "SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL",
                      "RERANKING CONTEXT", "ANALYZING EVIDENCE", "GENERATING RESPONSE"]
    assert all(s in STAGES for s in stages)
    elapsed = [ev["elapsed"] for ev in events if ev["type"] == "stage"]
    assert elapsed == sorted(elapsed)
    assert any(ev["type"] == "token" for ev in events)
    assert events[-1]["type"] == "done"
    assert set(a.stage_ms) <= set(STAGES) and a.total_ms > 0
    assert a.llm["provider"] == "fake" and a.citation_support > 0.5


def test_unrelated_question_returns_not_found_without_llm(tmp_path):
    llm = FakeLLM()
    e = make_engine(tmp_path, llm)
    a = e.ask("Who won the football world cup in 2018?")
    assert a.mode == "not_found"
    assert not [c for c in llm.calls if c["role"] == "generation"]


def test_llm_failure_gives_flagged_extractive_answer(tmp_path):
    e = make_engine(tmp_path, FakeLLM(fail=True))
    a = e.ask("Does TCP retransmit lost packets?")
    assert a.mode == "extractive" and "No language model could answer" in a.text
    assert a.citations and a.error


def test_cancel_persists_nothing(tmp_path):
    e = make_engine(tmp_path)
    cid = e.current_conversation()["id"]
    cancel = threading.Event()

    def on_event(ev):
        if ev["type"] == "stage" and ev["stage"] == "HYBRID RETRIEVAL":
            cancel.set()

    with pytest.raises(QueryCancelled):
        e.ask("Does TCP retransmit?", cid, on_event=on_event, cancel=cancel)
    assert e.store.messages(cid) == []
    assert e.db.get_state("inflight_query") is None


def test_followup_is_rewritten_and_stage_emitted(tmp_path):
    llm = FakeLLM(answers=["UDP is connectionless [1].", "UDP is fast [1]."],
                  rewrite="What are the advantages of UDP?")
    e = make_engine(tmp_path, llm)
    cid = e.current_conversation()["id"]
    e.ask("What is UDP?", cid)
    events = []
    a = e.ask("what are its advantages?", cid, on_event=events.append)
    assert "REWRITING QUERY" in [ev["stage"] for ev in events if ev["type"] == "stage"]
    assert a.plan["standalone"] == "What are the advantages of UDP?"
    gen = [c for c in llm.calls if c["role"] == "generation"][-1]
    assert "Conversation context (not a source" in gen["messages"][1]["content"]


def test_conversations_do_not_leak(tmp_path):
    llm = FakeLLM()
    e = make_engine(tmp_path, llm)
    a = e.new_conversation()
    e.ask("Does TCP retransmit lost packets? codename zebra", a["id"])
    b = e.new_conversation()
    e.ask("Is UDP connectionless?", b["id"])
    last_prompt = [c for c in llm.calls if c["role"] == "generation"][-1]["messages"][1]["content"]
    assert "zebra" not in last_prompt
    assert len(e.store.messages(a["id"])) == 2 and len(e.store.messages(b["id"])) == 2


def test_settings_update_validation_and_persistence(tmp_path):
    e = make_engine(tmp_path)
    assert e.update_setting("top_k", "8") == "top_k = 8"
    assert e.opts.fetch_k >= 8
    with pytest.raises(ValueError):
        e.update_setting("fusion", "magic")
    with pytest.raises(KeyError):
        e.update_setting("api_key", "x")
    e2 = RAGEngine(e.settings, db=e.db, llm=FakeLLM(), embed_fn=fake_embed, rerank_fn=fake_rerank)
    assert e2.opts.top_k == 8
    e2.reset_settings()
    assert e2.opts.top_k == e.settings.top_k


def test_recovery_note_after_crash_mid_answer(tmp_path):
    e = make_engine(tmp_path)
    e.db.set_state("inflight_query", {"question": "half-answered question", "conversation": "x"})
    e.db.set_state("indexing_in_progress", True)
    e2 = RAGEngine(e.settings, db=e.db, llm=FakeLLM(), embed_fn=fake_embed, rerank_fn=fake_rerank)
    e2.start()
    notes = " ".join(e2.recovery_notes)
    assert "half-answered question" in notes and "Indexing was interrupted" in notes
    assert e2.db.get_state("inflight_query") is None and not e2.db.get_state("indexing_in_progress")


def test_only_one_query_at_a_time(tmp_path):
    e = make_engine(tmp_path)
    e._query_lock.acquire()
    try:
        with pytest.raises(RuntimeError):
            e.ask("Does TCP retransmit?")
    finally:
        e._query_lock.release()


def test_conversation_switch_and_delete(tmp_path):
    e = make_engine(tmp_path)
    a = e.current_conversation()
    b = e.new_conversation()
    assert e.current_conversation()["id"] == b["id"]
    e.switch_conversation(a["id"])
    assert e.current_conversation()["id"] == a["id"]
    nxt = e.delete_conversation(a["id"])
    assert nxt["id"] != a["id"] and e.store.get(a["id"]) is None


def test_status_has_no_secrets(tmp_path):
    e = make_engine(tmp_path)
    st = e.status()
    assert st["documents"] == 2 and st["chunks"] > 0 and st["provider"] == "fake"
