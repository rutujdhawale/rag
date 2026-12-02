"""Headless Textual tests (App.run_test) for the terminal UI.

pytest-asyncio is not a dependency, so each test drives the pilot with asyncio.run.
"""

import asyncio
import threading

from tests.fakes import FakeLLM
from tests.test_core_engine import make_engine
from ui.app import AssistantMessage, HybridRAGApp, PromptArea, UserMessage


# ----------------------------------------------------------------------------- app
def _app(tmp_path, answers=None, llm=None):
    e = make_engine(tmp_path, llm or FakeLLM(answers=answers or ["TCP retransmits lost packets [1]."]))
    return e, HybridRAGApp(engine=e, sync_on_start=False, warmup=False)


async def _wait(pilot, cond, timeout=10.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("timed out waiting for the UI")
        await pilot.pause(0.05)


async def _type(pilot, app, text):
    app.prompt.text = text
    await pilot.press("enter")


def test_ask_streams_answer_with_sources_and_stage_timeline(tmp_path):
    e, app = _app(tmp_path)
    seen_stages = []

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            orig = app._set_stage
            app._set_stage = lambda s: (seen_stages.append(s), orig(s))[1]
            await _type(pilot, app, "Does TCP retransmit lost packets?")
            await _wait(pilot, lambda: app.busy is None and app.last_assistant is not None
                        and app.last_assistant.sources is not None)
            msgs = list(app.query(AssistantMessage))
            assert len(msgs) == 1 and "retransmits" in msgs[-1].buffer + str(msgs[-1].body._markdown)
            assert "fake · fake-model" in str(msgs[-1].footer.render())
            assert len(list(app.query(UserMessage))) == 1
            assert "Sources" in msgs[-1].sources.title
            assert msgs[-1].sources.collapsed
            await pilot.press("ctrl+s")
            assert not msgs[-1].sources.collapsed
            assert not app.panel.has_class("active")      # thinking panel hides when idle
            assert not app.query("#sphere")
            assert app.prompt.text == "" and app.prompt.input_history[-1].startswith("Does TCP")
            app.save_screenshot(str(tmp_path / "shot.svg"))

    asyncio.run(run())
    assert seen_stages[:3] == ["UNDERSTANDING QUERY", "SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL"]
    assert seen_stages[-1] == "GENERATING RESPONSE"
    assert (tmp_path / "shot.svg").read_text(encoding="utf-8").startswith("<svg")
    assert len(e.store.messages(e.current_conversation()["id"])) == 2


def test_commands_render_and_switch_conversations(tmp_path):
    e, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            app.prompt.text = "/se"
            await pilot.pause()
            assert app.query_one("#suggest").has_class("active")
            await _type(pilot, app, "/new Second chat")
            await pilot.pause()
            assert e.current_conversation()["title"] == "Second chat"
            await _type(pilot, app, "/documents")
            await pilot.pause()
            await _type(pilot, app, "/bogus")
            await pilot.pause()
            assert app.query(".note.error")
            await _type(pilot, app, "/theme light")
            await pilot.pause()
            assert app.theme == "hybrid-light" and e.db.get_state("theme") == "light"
            await pilot.press("f2")                       # cycles dark -> teal -> light
            assert app.theme == "hybrid-dark"
            await pilot.press("f2")
            assert app.theme == "hybrid-teal" and e.db.get_state("theme") == "teal"
            await _type(pilot, app, "/theme light")
            await pilot.pause()
            assert app.theme == "hybrid-light"
            await _type(pilot, app, "/theme blue")
            await pilot.pause()
            assert app.theme == "hybrid-light" and len(app.query(".note.error")) == 2

    asyncio.run(run())


def test_escape_cancels_running_answer_and_persists_nothing(tmp_path):
    gate = threading.Event()

    class SlowLLM(FakeLLM):
        def complete(self, role, messages, stream=False, on_event=None, cancel=None, **kw):
            if role == "generation":
                gate.set()
                while cancel is not None and not cancel.is_set():
                    cancel.wait(0.02)
            return super().complete(role, messages, stream, on_event, cancel, **kw)

    e, app = _app(tmp_path, llm=SlowLLM())
    cid = e.current_conversation()["id"]

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await _type(pilot, app, "Does TCP retransmit lost packets?")
            await _wait(pilot, gate.is_set)
            assert app.busy == "answer" and app.panel.has_class("active")
            await pilot.press("escape")
            await _wait(pilot, lambda: app.busy is None)

    asyncio.run(run())
    assert e.store.messages(cid) == []


def test_input_history_walks_with_up_and_down(tmp_path):
    _, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(100, 30)) as pilot:
            await _wait(pilot, lambda: app.ready)
            p = app.query_one(PromptArea)
            p.input_history = ["first", "second"]
            p.text = "draft"
            await pilot.press("up")
            assert p.text == "second"
            await pilot.press("up")
            assert p.text == "first"
            await pilot.press("down", "down")
            assert p.text == "draft"
            await pilot.press("shift+enter")
            assert "\n" in p.text

    asyncio.run(run())


# ----------------------------------------------------------------------------- interaction
def test_suggestions_navigate_with_arrows_and_complete(tmp_path):
    e, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            app.prompt.text = "/s"
            await pilot.pause()
            opts = app.query_one("#suggest")
            assert opts.has_class("active") and app.suggest_active and opts.option_count >= 2
            first = opts.highlighted
            await pilot.press("down")
            assert opts.highlighted == (first or 0) + 1
            await pilot.press("tab")
            await pilot.pause()
            assert app.prompt.text.startswith("/s") and app.prompt.text.endswith(" ")
            assert app.prompt.text.strip() in ("/sessions", "/switch", "/settings", "/sources")

    asyncio.run(run())


def test_enter_on_partial_command_completes_instead_of_erroring(tmp_path):
    e, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await _type(pilot, app, "/docu")
            await pilot.pause()
            assert app.prompt.text.strip() == "/documents"

    asyncio.run(run())


def test_scrolling_up_pauses_follow_and_jump_bar_returns(tmp_path):
    e, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(100, 24)) as pilot:
            await _wait(pilot, lambda: app.ready)
            for _ in range(3):
                await _type(pilot, app, "/help")
                await pilot.pause()
            assert app.chat.max_scroll_y > 0
            await pilot.press("pageup")
            await pilot.pause(0.2)
            assert not app.follow
            app._autoscroll()                 # new output arrives while scrolled up
            jump = app.query_one("#jump")
            assert jump.has_class("active")
            await pilot.press("ctrl+end")
            await pilot.pause(0.2)
            assert app.follow and not jump.has_class("active")
            assert app.chat.scroll_y >= app.chat.max_scroll_y - 1

    asyncio.run(run())


def test_source_expands_on_click_and_copy_answer(tmp_path):
    from ui.app import SourceRow
    e, app = _app(tmp_path)
    copied = []

    async def run():
        async with app.run_test(size=(120, 50)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await pilot.press("ctrl+y")
            await pilot.pause()
            app.copy_to_clipboard = copied.append
            await _type(pilot, app, "Does TCP retransmit lost packets?")
            await _wait(pilot, lambda: app.busy is None and app.last_assistant is not None
                        and app.last_assistant.sources is not None)
            await _type(pilot, app, "/copy")
            await pilot.pause()
            assert copied and "retransmits" in copied[-1]
            row = app.query(SourceRow).first()
            row.full = "word " * 200          # force a long passage
            row.update(row._content())
            row.on_click()
            assert row.expanded and "less" in str(row.render())
            row.on_click()
            assert not row.expanded

    asyncio.run(run())


def test_clicking_user_message_puts_it_back_in_prompt(tmp_path):
    e, app = _app(tmp_path)

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await _type(pilot, app, "Does TCP retransmit lost packets?")
            await _wait(pilot, lambda: app.busy is None and app.last_assistant is not None)
            app.query(UserMessage).first().on_click()
            await pilot.pause()
            assert app.prompt.text == "Does TCP retransmit lost packets?"

    asyncio.run(run())


def test_load_earlier_pages_long_conversations(tmp_path):
    from ui.app import HISTORY_PAGE, LoadEarlier
    e, app = _app(tmp_path)
    cid = e.current_conversation()["id"]
    for i in range(HISTORY_PAGE + 5):
        e.store.add_message(cid, "user" if i % 2 == 0 else "assistant", f"message {i}")

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await pilot.pause()
            more = app.query(LoadEarlier)
            assert len(more) == 1 and more.first().hidden == 5
            more.first().on_click()
            await pilot.pause()
            assert not app.query(LoadEarlier)

    asyncio.run(run())


def test_ctrl_c_twice_quits_once_only_warns(tmp_path):
    e, app = _app(tmp_path)
    exits = []

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            app.exit = lambda *a, **k: exits.append(1)
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert not exits
            app._ctrl_c_at -= 5                # the first press expired
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert not exits
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert exits == [1]

    asyncio.run(run())


def test_web_fallback_shows_searching_the_web_in_the_panel(tmp_path):
    from tests.test_websearch import CountingSearch, ToolLLM

    llm = ToolLLM([("say", "Python 3.14 was released in October 2025 [{py}].")])
    e, app = _app(tmp_path, llm=llm)
    e.web = CountingSearch()
    e.set_web_search(True)
    seen, stats = [], []

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            assert "web on" in str(app.query_one("#header").render())
            orig_stage, orig_stats = app._set_stage, app._set_stats
            app._set_stage = lambda s: (seen.append(s), orig_stage(s))[1]
            app._set_stats = lambda line: (stats.append(line), orig_stats(line))[1]
            await _type(pilot, app, "When was Python 3.14 released?")
            await _wait(pilot, lambda: app.busy is None and app.last_assistant is not None
                        and app.last_assistant.sources is not None)
            assert "SEARCHING THE WEB" in seen
            assert any("searching the web" in s for s in stats) and any("kept" in s for s in stats)
            assert "web: 1 search" in str(app.last_assistant.footer.render())

    asyncio.run(run())


def test_web_command_forces_a_search(tmp_path):
    from tests.test_websearch import CountingSearch, ToolLLM

    llm = ToolLLM([("say", "TCP retransmits lost packets [1].")])
    e, app = _app(tmp_path, llm=llm)
    e.web = CountingSearch()
    e.set_web_search(True)

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait(pilot, lambda: app.ready)
            await _type(pilot, app, "/web Does TCP retransmit lost packets?")
            await _wait(pilot, lambda: app.busy is None and app.last_assistant is not None
                        and app.last_assistant.sources is not None)
            assert e.web.queries and len(list(app.query(UserMessage))) == 1

    asyncio.run(run())


def test_startup_says_loading_and_indexes_only_new_files(tmp_path):
    e = make_engine(tmp_path, FakeLLM())
    app = HybridRAGApp(engine=e, sync_on_start=True, warmup=False)
    seen = []

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            orig = app._set_stage
            app._set_stage = lambda s: (seen.append(s), orig(s))[1]
            await _wait(pilot, lambda: app.ready)

    asyncio.run(run())
    assert "INDEXING" not in seen   # nothing changed since make_engine indexed the folder
