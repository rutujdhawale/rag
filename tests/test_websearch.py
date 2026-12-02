"""Web search: Tavily client, the checks every web result passes (source validation,
deduplication, relevance), the conditional fallback after hybrid retrieval and grading,
the model's web_search tool, and streamed tool-call parsing."""

import json
import re
from types import SimpleNamespace

import pytest

from core.providers import LLMClient, LLMResult
from core.retrieval import ScoredChunk
from core.websearch import (TOOL_NAME, TavilySearch, WebCheck, WebResult, WebSearchError, check_results,
                            normalize_url, run_search, to_chunks, validate_source)
from tests.fakes import ScriptedClient, fake_rerank
from tests.test_core_engine import make_engine

PY1 = ("Python 3.14 was released in October 2025. The Python 3.14 release adds free-threading support "
       "and template strings, and Python 3.14 is the current stable release.")
PY2 = ("What's new in Python 3.14: deferred evaluation of annotations, template string literals and an "
       "experimental JIT. Python 3.14 was released in October 2025.")
TAVILY_JSON = {"results": [
    {"title": "Python 3.14 released", "url": "https://example.org/py314", "content": PY1, "score": 0.9},
    {"title": "What's new", "url": "https://example.org/whatsnew", "content": PY2, "score": 0.7},
]}


class FakeResp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data or {}

    def json(self):
        return self._data


def fake_post(status=200, data=TAVILY_JSON, sink=None):
    def post(url, json=None, headers=None, timeout=None):
        if sink is not None:
            sink.append({"url": url, "json": json, "headers": headers})
        return FakeResp(status, data)
    return post


def relevant(query, texts):  # every result counts as relevant
    return [5.0] * len(texts)


# ----------------------------------------------------------------------------- Tavily client
def test_tavily_parses_results_and_sends_key():
    sent = []
    t = TavilySearch(api_key="tvly-test", max_results=3, post=fake_post(sink=sent))
    res = t.search("python 3.14 release")
    assert [r.url for r in res] == ["https://example.org/py314", "https://example.org/whatsnew"]
    assert sent[0]["json"]["query"] == "python 3.14 release" and sent[0]["json"]["max_results"] == 3
    assert sent[0]["headers"]["Authorization"] == "Bearer tvly-test"


def test_tavily_errors_are_reported():
    assert not TavilySearch(api_key="").configured
    with pytest.raises(WebSearchError):
        TavilySearch(api_key="").search("x")
    with pytest.raises(WebSearchError, match="401"):
        TavilySearch(api_key="bad", post=fake_post(401)).search("x")


# ----------------------------------------------------------------------------- checks
def test_source_validation():
    ok = "x" * 100
    assert validate_source("https://docs.python.org/3/whatsnew/", ok) == ""
    assert validate_source("ftp://example.org/file", ok) == "invalid url"
    assert validate_source("http://192.168.1.4/page", ok) == "invalid host"
    assert validate_source("http://localhost:8000/", ok) == "invalid host"
    assert validate_source("https://www.pinterest.com/pin/1", ok) == "blocked domain"
    assert validate_source("https://example.org/a", "short") == "too little text"


def test_normalize_url_ignores_tracking_and_www():
    assert normalize_url("https://www.Example.org/a/?utm_source=x&b=1#top") == normalize_url("http://example.org/a?b=1")


def _res(url, text):
    return WebResult(url, url, text)


def test_check_drops_invalid_duplicate_and_irrelevant_results():
    results = [_res("https://example.org/py314", PY1),
               _res("https://www.example.org/py314/?utm_source=feed", PY1 + " Extra."),  # same page
               _res("https://mirror.example.net/copy", PY1),                               # same text
               _res("https://www.pinterest.com/pin/2", PY2),                               # blocked
               _res("https://example.org/cooking", "A slow-cooked tomato sauce needs garlic, olive oil, "
                                                   "basil and two hours on a low heat to taste right.")]
    kept, dropped = check_results(results, "When was Python 3.14 released?", [],
                                  WebCheck(rerank_fn=fake_rerank, min_relevance=-4.0))
    assert [sc.chunk.source for sc in kept] == ["https://example.org/py314"]
    assert dropped == {"duplicate": 2, "blocked domain": 1, "low relevance": 1}
    assert kept[0].rerank_score is not None


def test_check_dedups_against_existing_context_and_caps_results():
    doc = to_chunks([_res("https://example.org/py314", PY1)])
    many = [_res(f"https://site{i}.example.org/p", f"Distinct page {i}: " + PY2.replace("3.14", f"3.14 ({i})"))
            for i in range(4)]
    kept, dropped = check_results([_res("https://example.org/py314", PY1)] + many, "python 3.14", doc,
                                  WebCheck(rerank_fn=relevant, max_keep=2, dedup_threshold=0.99))
    assert len(kept) == 2 and dropped["duplicate"] == 1 and dropped["over the limit"] == 2


def test_run_search_numbers_kept_results_and_skips_known_urls():
    t = TavilySearch(api_key="k", post=fake_post())
    check = WebCheck(rerank_fn=relevant)
    text, new, rec = run_search(t, "py", [], 4, check)
    assert "[4] (https://example.org/py314)" in text and "[5]" in text
    assert rec.results == 2 and rec.received == 2 and new[0].chunk.file_type == "web"
    _, again, rec2 = run_search(t, "py", new, 6, check)
    assert again == [] and rec2.results == 0 and rec2.dropped == {"duplicate": 2}


def test_run_search_failure_is_a_message_not_a_crash():
    t = TavilySearch(api_key="k", post=fake_post(500))
    text, new, rec = run_search(t, "py", [], 1)
    assert new == [] and "failed" in text and rec.error


# ----------------------------------------------------------------------------- provider
def _tc_chunk(index, id=None, name=None, args=None):
    fn = SimpleNamespace(name=name, arguments=args)
    tc = SimpleNamespace(index=index, id=id, function=fn)
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc]))],
                           usage=None)


def test_streamed_tool_call_is_assembled():
    parts = [_tc_chunk(0, "call_1", TOOL_NAME, ""), _tc_chunk(0, args='{"query": '),
             _tc_chunk(0, args='"python 3.14"}')]
    client = ScriptedClient([("stream", parts, None)])
    llm = LLMClient(["groq"], env={"GROQ_API_KEY": "x"}, client_factory=lambda p: client)
    r = llm.complete("generation", [{"role": "user", "content": "hi"}], stream=True,
                     tools=[{"type": "function"}], tool_choice="auto")
    assert r.text == "" and r.tool_calls == [{"id": "call_1", "name": TOOL_NAME,
                                               "arguments": '{"query": "python 3.14"}'}]
    assert client.calls[0]["tools"] and client.calls[0]["tool_choice"] == "auto"


def test_no_tools_means_no_tool_kwargs():
    client = ScriptedClient(["plain answer"])
    llm = LLMClient(["groq"], env={"GROQ_API_KEY": "x"}, client_factory=lambda p: client)
    llm.complete("generation", [{"role": "user", "content": "hi"}])
    assert "tools" not in client.calls[0] and "tool_choice" not in client.calls[0]


# ----------------------------------------------------------------------------- engine
class ToolLLM:
    """Scripted model: each generation call pops a step, either ("call", query) or ("say", text).
    In "say" text, {py} becomes the source number of https://example.org/py314."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []
        self.provider, self.model, self.preferred = "fake", "fake-model", None
        self.order, self.role_models, self.allow_fallback = ["fake"], {}, True

    def chain(self, role):
        return ["fake"]

    def primary(self):
        return "fake"

    def model_for(self, provider, role):
        return self.model

    def configured(self):
        return ["fake"]

    def complete(self, role, messages, stream=False, on_event=None, cancel=None, tools=None,
                 tool_choice=None, **kw):
        self.calls.append({"role": role, "messages": [dict(m) for m in messages], "tools": tools,
                           "tool_choice": tool_choice})
        if role == "rewrite":
            return LLMResult(text="rewritten", provider="fake", model=self.model, role=role)
        kind, val = self.steps.pop(0) if self.steps else ("say", "TCP is reliable [1].")
        if kind == "call" and tools and tool_choice != "none":
            return LLMResult(text="", provider="fake", model=self.model, role=role, prompt_tokens=10,
                             completion_tokens=2, tool_calls=[{"id": f"c{len(self.calls)}", "name": TOOL_NAME,
                                                                "arguments": json.dumps({"query": val})}])
        text = val if kind == "say" else "Nothing more to add [1]."
        if "{py}" in text:
            everything = "\n".join(m.get("content") or "" for m in messages)
            text = text.replace("{py}", re.search(r"\[(\d+)\] \(https://example.org/py314\)", everything).group(1))
        if on_event:
            on_event({"type": "token", "text": text})
        return LLMResult(text=text, provider="fake", model=self.model, role=role, prompt_tokens=20,
                         completion_tokens=8)

    def gen_calls(self):
        return [c for c in self.calls if c["role"] == "generation"]


class CountingSearch(TavilySearch):
    def __init__(self, status=200, data=TAVILY_JSON):
        super().__init__(api_key="k", post=fake_post(status, data))
        self.queries = []

    def search(self, query, max_results=None):
        self.queries.append(query)
        return super().search(query, max_results)


def engine(tmp_path, llm, search=None, on=True):
    e = make_engine(tmp_path, llm)
    e.web = search or CountingSearch()
    e.set_web_search(on)
    return e


def stages(events):
    return [ev["stage"] for ev in events if ev["type"] == "stage"]


def test_web_not_used_without_key(tmp_path):
    llm = ToolLLM([("say", "TCP retransmits lost packets [1].")])
    e = make_engine(tmp_path, llm)  # conftest clears TAVILY_API_KEY
    assert not e.web_available and e.status()["web_search"] == "no key"
    e.ask("Does TCP retransmit lost packets?")
    assert llm.gen_calls()[0]["tools"] is None
    assert "web_search" not in llm.gen_calls()[0]["messages"][0]["content"]


def test_strong_documents_skip_the_web(tmp_path):
    llm = ToolLLM([("say", "TCP retransmits lost packets [1].")])
    e = engine(tmp_path, llm)
    events = []
    a = e.ask("Does TCP retransmit lost packets?", on_event=events.append)
    assert e.web.queries == [] and "SEARCHING THE WEB" not in stages(events)
    assert a.mode == "llm" and a.web == [] and a.citations[0]["source"] == "tcp.txt"


def test_weak_documents_fall_back_to_checked_web_results(tmp_path):
    llm = ToolLLM([("say", "Python 3.14 was released in October 2025 [{py}].")])
    e = engine(tmp_path, llm)
    events = []
    a = e.ask("When was Python 3.14 released?", on_event=events.append)
    st = stages(events)
    # grading happens first, then the web, then generation
    assert st.index("ANALYZING EVIDENCE") < st.index("SEARCHING THE WEB") < st.index("GENERATING RESPONSE")
    assert e.web.queries and a.retrieval["web_fallback"] == "weak evidence"
    assert a.mode == "llm" and a.citations[0]["source"] == "https://example.org/py314"
    assert a.web[0]["received"] == 2 and a.web[0]["results"] >= 1
    assert any(c["kind"] == "web" for c in a.context)
    res = next(ev for ev in events if ev["type"] == "web_results")
    assert res["sources"] and res["sources"][0]["kind"] == "web"
    # web results reach the model inside the sources, so the first call needs no tool round
    assert "https://example.org/py314" in llm.gen_calls()[0]["messages"][-1]["content"]


def test_irrelevant_web_results_never_reach_the_model(tmp_path):
    llm = ToolLLM([])
    e = engine(tmp_path, llm)
    a = e.ask("Who won the football world cup in 2018?")   # docs unrelated, web results about Python
    assert e.web.queries and a.web[0]["dropped"].get("low relevance") == 2
    assert a.mode == "not_found" and not llm.gen_calls()


def test_web_off_keeps_documents_only(tmp_path):
    llm = ToolLLM([])
    e = engine(tmp_path, llm, on=False)
    a = e.ask("Who won the football world cup in 2018?")
    assert a.mode == "not_found" and not llm.gen_calls() and e.web.queries == []
    assert e.status()["web_search"] == "off"


def test_model_tool_call_goes_through_the_same_checks(tmp_path):
    llm = ToolLLM([("call", "python 3.14 release"), ("say", "TCP retransmits lost packets [1].")])
    e = engine(tmp_path, llm)
    events = []
    a = e.ask("Does TCP retransmit lost packets?", on_event=events.append)
    gen = llm.gen_calls()
    assert gen[0]["tool_choice"] == "auto" and [m["role"] for m in gen[1]["messages"]][-2:] == ["assistant", "tool"]
    # the results are about Python, not the question about TCP: the relevance check drops both
    assert a.web[0]["results"] == 0 and a.web[0]["dropped"] == {"low relevance": 2}
    assert "no usable results" in gen[1]["messages"][-1]["content"]
    assert a.llm["rounds"] == 2 and a.llm["prompt_tokens"] == 30


def test_call_limit_counts_the_fallback_and_forces_a_final_answer(tmp_path):
    llm = ToolLLM([("call", "a"), ("call", "b"), ("call", "c"), ("say", "done [1].")])
    e = engine(tmp_path, llm)
    e.settings.web_max_calls = 2
    a = e.ask("Does TCP retransmit lost packets?")
    gen = llm.gen_calls()
    assert len(a.web) == 2 and gen[-1]["tool_choice"] == "none"


def test_force_web_searches_even_with_strong_documents(tmp_path):
    llm = ToolLLM([("say", "TCP retransmits lost packets [1].")])
    e = engine(tmp_path, llm)
    a = e.ask("Does TCP retransmit lost packets?", force_web=True)
    assert e.web.queries and a.retrieval["web_fallback"] == "user asked"
    assert llm.gen_calls()[0]["tool_choice"] == "auto"


def test_force_web_without_key_raises(tmp_path):
    e = make_engine(tmp_path, ToolLLM([]))
    with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
        e.ask("x", force_web=True)


def test_failed_search_still_answers_from_documents(tmp_path):
    llm = ToolLLM([("call", "tcp"), ("say", "TCP retransmits lost packets [1].")])
    e = engine(tmp_path, llm, search=CountingSearch(500))
    a = e.ask("Does TCP retransmit lost packets?")
    assert a.mode == "llm" and a.web[0]["error"] and a.citations[0]["source"] == "tcp.txt"


def test_web_setting_persists(tmp_path):
    e = engine(tmp_path, ToolLLM([]), on=False)
    from core.rag_engine import RAGEngine
    from tests.fakes import fake_embed

    e2 = RAGEngine(e.settings, db=e.db, llm=ToolLLM([]), embed_fn=fake_embed, rerank_fn=fake_rerank)
    assert e2.web_enabled is False


# ----------------------------------------------------------------------------- startup indexing
def test_startup_skips_sync_when_no_file_changed(tmp_path):
    e = make_engine(tmp_path)
    assert e.index.pending_changes(e.settings.data_dir) == []
    events = []
    assert e.start(progress=events.append) is None and events == []   # nothing to index
    (e.settings.data_dir / "new.txt").write_text("A brand new file about routers and switches. " * 5,
                                                 encoding="utf-8")
    assert e.index.pending_changes(e.settings.data_dir) == ["new.txt"]
    report = e.start(progress=events.append)
    assert report is not None and report.added == ["new.txt"] and events
    assert e.index.pending_changes(e.settings.data_dir) == []
