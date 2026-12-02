"""Query planning (follow-ups, decomposition, acronyms) and answer/citation parsing."""

from core.answer import build_messages, citation_support, parse_answer
from core.index import Chunk
from core.query import (QueryAnalyzer, build_acronym_map, decompose_heuristic, expand_terms,
                        needs_followup_resolution)
from core.retrieval import ScoredChunk
from tests.fakes import FakeLLM


def chunks(*texts):
    return [ScoredChunk(Chunk(f"d:{i}", "d", f"doc{i}.pdf", i + 1, i, t, len(t.split()), "pdf"), 1.0, rerank_score=3.0)
            for i, t in enumerate(texts)]


def test_followup_detection():
    assert not needs_followup_resolution("what are its advantages?", has_history=False)
    assert needs_followup_resolution("what are its advantages?", has_history=True)
    assert needs_followup_resolution("and the disadvantages?", True)
    assert needs_followup_resolution("why?", True)
    assert not needs_followup_resolution("Explain the OSI model layers in detail", True)


def test_decomposition():
    assert decompose_heuristic("What is the difference between TCP and UDP?") == ["TCP", "UDP"]
    assert decompose_heuristic("BM25 vs dense retrieval") == ["BM25", "dense retrieval"]
    assert len(decompose_heuristic("What is TCP? What is UDP?")) == 2
    assert decompose_heuristic("What is TCP?") == []


def test_acronym_mining_and_expansion():
    acr = build_acronym_map(["The User Datagram Protocol (UDP) is fast.", "RAG (Retrieval Augmented Generation) helps."])
    assert acr["UDP"] == "User Datagram Protocol"
    assert acr["RAG"].startswith("Retrieval")
    assert expand_terms("is UDP reliable", acr) == {"UDP": "User Datagram Protocol"}
    assert expand_terms("is User Datagram Protocol UDP reliable", acr) == {}


def test_plan_standalone_question_costs_no_llm_call():
    llm = FakeLLM()
    p = QueryAnalyzer(llm).plan("What is the OSI model?", [])
    assert p.llm_calls == 0 and not llm.calls and p.search_queries == ["What is the OSI model?"]


def test_plan_followup_uses_llm_rewrite():
    llm = FakeLLM(rewrite="What are the advantages of TCP?")
    turns = [{"role": "user", "content": "What is TCP?"}, {"role": "assistant", "content": "TCP is reliable."}]
    p = QueryAnalyzer(llm).plan("what are its advantages?", turns)
    assert p.rewritten and p.standalone == "What are the advantages of TCP?" and p.llm_calls == 1


def test_plan_followup_heuristic_when_llm_fails():
    llm = FakeLLM(fail_roles={"rewrite"})
    turns = [{"role": "user", "content": "Explain kerberos authentication"}, {"role": "assistant", "content": "..."}]
    p = QueryAnalyzer(llm).plan("what about its weaknesses?", turns)
    assert "kerberos" in p.standalone.lower()


def test_plan_adds_expansion_variant():
    p = QueryAnalyzer(None, {"UDP": "User Datagram Protocol"}).plan("Is UDP reliable?", [])
    assert any("User Datagram Protocol" in q for q in p.search_queries)


def test_parse_answer_maps_citations_to_chunks():
    ctx = chunks("TCP guarantees ordered delivery.", "UDP has no retransmission.")
    p = parse_answer("TCP guarantees ordered delivery [1]. UDP has no retransmission [2]. Also [7].", ctx)
    assert [c.number for c in p.citations] == [1, 2]
    assert p.citations[1].source == "doc1.pdf" and p.citations[1].page == 2 and p.citations[1].chunk_id == "d:1"
    assert p.invalid_citations == [7] and "[7]" not in p.text


def test_parse_grouped_citations_and_not_found():
    ctx = chunks("a", "b", "c")
    assert [c.number for c in parse_answer("Both are true [3, 1].", ctx).citations] == [3, 1]
    nf = parse_answer("NOT_FOUND\nThe documents do not cover this.", ctx)
    assert nf.not_found and nf.citations == [] and "do not cover" in nf.text


def test_uncited_sentences_counted():
    p = parse_answer("This is a long factual sentence with no citation at all here. Short one [1].", chunks("x"))
    assert p.uncited_sentences == 1


def test_citation_support_scores():
    ctx = chunks("TCP retransmits lost packets and guarantees ordered delivery.")
    good = citation_support(parse_answer("TCP retransmits lost packets [1].", ctx))
    bad = citation_support(parse_answer("Bananas are yellow fruit grown in tropics [1].", ctx))
    assert good > 0.6 > bad


def test_build_messages_marks_memory_as_not_a_source():
    msgs = build_messages("why?", chunks("x"), "user: earlier", "Why is TCP reliable?")
    body = msgs[1]["content"]
    assert "not a source" in body and "[1] (doc0.pdf, page 1)" in body and "Interpreted as" in body


def test_fullwidth_and_dagger_citations_are_parsed():
    cs = chunks("Alan Turing proposed the Turing Test in 1950.", "DNS maps names to IP addresses.")
    p = parse_answer("Turing proposed it in 1950【1】. DNS maps names【2†L1-L3】.", cs)
    assert [c.number for c in p.citations] == [1, 2]
    assert "[1]" in p.text and "【" not in p.text
    assert citation_support(p) > 0.5


def test_citation_only_line_joins_bullet_above():
    cs = chunks("TCP is a connection oriented protocol with retransmission of lost packets.")
    p = parse_answer("- TCP is connection oriented and retransmits lost packets.  \n  [1]\n- done", cs)
    assert "packets. [1]" in p.text and "\n  [1]" not in p.text
    assert p.uncited_sentences == 0


def test_weak_extra_citation_is_pruned():
    cs = chunks("Alan Turing proposed the Turing Test in 1950 in his paper.",
                "Deep Blue defeated Kasparov in the 1997 chess rematch.")
    p = parse_answer("Alan Turing proposed the Turing Test in 1950 [1][2].", cs)
    assert [c.number for c in p.citations] == [1] and p.pruned_citations == 1
    assert "[2]" not in p.text


def test_supporting_second_citation_is_kept():
    cs = chunks("TCP is connection oriented and reliable.", "UDP is connectionless and faster than TCP.")
    p = parse_answer("TCP is connection oriented while UDP is connectionless and faster [1][2].", cs)
    assert [c.number for c in p.citations] == [1, 2] and p.pruned_citations == 0


def test_uncited_table_row_and_bullet_get_matching_source():
    cs = chunks("The main tab shows daily visits, revenue and waiting time for each department.",
                "The doctor tab lists doctor ratings, consultation counts and specialities.")
    text = ("| Tab | Shows |\n|---|---|\n| Main | daily visits, revenue and waiting time per department |\n"
            "| Doctor | doctor ratings, consultation counts and specialities |\n\n"
            "- Bananas grow in tropical climates around the world today.")
    p = parse_answer(text, cs)
    assert "department [1] |" in p.text and "specialities [2] |" in p.text
    assert p.auto_cited == 2
    assert "world today." in p.text and "today. [" not in p.text  # unrelated claim stays uncited
    assert p.uncited_sentences == 1


def test_code_blocks_and_headers_are_left_alone():
    cs = chunks("The OSI model has seven layers from physical to application.")
    text = "## OSI model has seven layers from physical\n```\nOSI model has seven layers physical\n```"
    assert parse_answer(text, cs).text == text


def test_reranker_cache_skips_repeat_pairs():
    from core.retrieval import Reranker

    calls = []

    def score(q, texts):
        calls.append(list(texts))
        return [float(len(t)) for t in texts]

    r = Reranker(score_fn=score)
    assert r.score("q", ["a", "bb"]) == [1.0, 2.0]
    assert r.score("q", ["bb", "ccc"]) == [2.0, 3.0]
    assert calls == [["a", "bb"], ["ccc"]] and r.cache_hits == 1
