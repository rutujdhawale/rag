"""
ui/app.py

Textual terminal UI for the Hybrid RAG research assistant.

Layout (top to bottom):
    header       app name, conversation, provider/model, index size
    chat         markdown messages, citations, collapsible sources
    thinking     the real pipeline stage, elapsed time, per-stage timings
                 and retrieval stats (only while working)
    suggestions  matching slash commands while typing "/" (Up/Down, Tab or click)
    input        multi-line prompt with history
    status bar   state, retrieval settings, last latency/tokens, key hints

All work runs in worker threads; the engine reports through events that are
marshalled back to the UI thread. Nothing on screen is simulated: spinners and
the activity sweep move only while work is really running, the indexing bar
fills from real file counts, and every number comes from the engine.

The chat follows new output only while you are at the bottom; scroll up and
it stays put, with a "new output below" bar to jump back.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import List, Optional

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import Collapsible, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ui.commands import ALIASES, COMMANDS, CommandResult, CommandRouter, answer_footer, suggestions

PIPELINE = ("UNDERSTANDING QUERY", "REWRITING QUERY", "SEARCHING KNOWLEDGE BASE", "HYBRID RETRIEVAL",
            "RERANKING CONTEXT", "ANALYZING EVIDENCE", "GENERATING RESPONSE")
# With web search on, the fallback search sits between grading and generation.
PIPELINE_WEB = PIPELINE[:-1] + ("SEARCHING THE WEB", "GENERATING RESPONSE")
STAGE_VERB = {"UNDERSTANDING QUERY": "Understanding", "REWRITING QUERY": "Rewriting",
              "SEARCHING KNOWLEDGE BASE": "Searching", "HYBRID RETRIEVAL": "Retrieving",
              "RERANKING CONTEXT": "Reranking", "ANALYZING EVIDENCE": "Analyzing",
              "GENERATING RESPONSE": "Generating", "SEARCHING THE WEB": "🌐 Searching the web",
              "INDEXING": "Indexing", "LOADING": "Loading"}
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
CARET = "▍"
HISTORY_PAGE = 40   # messages loaded per page when opening a conversation


def bar(width: int, color: str, frac: Optional[float] = None, phase: float = 0.0) -> Text:
    """A one-line bar. With `frac` it is a real progress bar; without, an
    indeterminate sweep that only says "working" (no fake percentage)."""
    width = max(4, width)
    t = Text()
    if frac is not None:
        full = int(round(max(0.0, min(1.0, frac)) * width))
        t.append("━" * full, style=f"bold {color}")
        t.append("━" * (width - full), style="dim")
        return t
    span = max(3, width // 6)
    pos = int(phase * 22) % (width + span) - span
    lo, hi = max(0, pos), max(0, min(width, pos + span))
    t.append("━" * lo, style="dim")
    t.append("━" * (hi - lo), style=f"bold {color}")
    t.append("━" * (width - max(lo, hi)), style="dim")
    return t


def fade_in(widget, duration: float = 0.25) -> None:
    widget.styles.opacity = 0.0
    widget.styles.animate("opacity", 1.0, duration=duration)

DARK = Theme(
    name="hybrid-dark", dark=True,
    primary="#e6e6e6", secondary="#9a9a9a", accent="#ffffff", warning="#d7b55a", error="#e06c6c",
    success="#8fbf8f", foreground="#e6e6e6", background="#0b0b0b", surface="#141414", panel="#1c1c1c",
)
LIGHT = Theme(
    name="hybrid-light", dark=False,
    primary="#1a1a1a", secondary="#666666", accent="#000000", warning="#9a7a1a", error="#b23b3b",
    success="#3b7a3b", foreground="#1a1a1a", background="#fafafa", surface="#f0f0f0", panel="#e6e6e6",
)
# The blue-green palette of the earlier Rich shell (#2DD4BF / #0D9488 / #5EEAD4).
TEAL = Theme(
    name="hybrid-teal", dark=True,
    primary="#2DD4BF", secondary="#5EEAD4", accent="#14B8A6", warning="#d7b55a", error="#e06c6c",
    success="#34d399", foreground="#e6f7f5", background="#071a19", surface="#0b2422", panel="#0F3B38",
)
THEMES = {"dark": DARK, "teal": TEAL, "light": LIGHT}   # F2 cycles in this order


# ----------------------------------------------------------------------------- widgets
class PromptArea(TextArea):
    """Multi-line input: Enter sends, Shift+Enter / Ctrl+J / Alt+Enter add a line,
    Up/Down on the first/last line walk the input history, Tab completes commands."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    class Completion(Message):
        pass

    class Navigate(Message):
        def __init__(self, delta: int) -> None:
            self.delta = delta
            super().__init__()

    def __init__(self, history: Optional[List[str]] = None, **kw) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, tab_behavior="focus", **kw)
        self.input_history: List[str] = list(history or [])
        self._hpos: Optional[int] = None
        self._draft = ""

    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        if key == "enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                self.post_message(self.Submitted(text))
            return
        if key in ("shift+enter", "ctrl+j", "alt+enter"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if key == "tab":
            event.prevent_default()
            event.stop()
            self.post_message(self.Completion())
            return
        if key in ("up", "down") and getattr(self.app, "suggest_active", False):
            event.prevent_default()
            event.stop()
            self.post_message(self.Navigate(-1 if key == "up" else 1))
            return
        row, _ = self.cursor_location
        if key == "up" and row == 0 and self.input_history:
            event.prevent_default()
            event.stop()
            if self._hpos is None:
                self._draft, self._hpos = self.text, len(self.input_history)
            self._hpos = max(0, self._hpos - 1)
            self._set(self.input_history[self._hpos])
            return
        if key == "down" and self._hpos is not None and row == self.document.line_count - 1:
            event.prevent_default()
            event.stop()
            self._hpos += 1
            if self._hpos >= len(self.input_history):
                self._hpos = None
                self._set(self._draft)
            else:
                self._set(self.input_history[self._hpos])
            return
        await super()._on_key(event)

    def _set(self, text: str) -> None:
        self.text = text
        last = self.document.line_count - 1
        self.move_cursor((last, len(self.document.get_line(last))))

    def remember(self, text: str) -> None:
        if not self.input_history or self.input_history[-1] != text:
            self.input_history.append(text)
        self.input_history = self.input_history[-200:]
        self._hpos = None
        self._draft = ""


class UserMessage(Static):
    """Your message. Click it to put the text back in the prompt."""

    def __init__(self, text: str) -> None:
        super().__init__(Text(text), classes="user-msg")
        self.message_text = text
        self.border_title = "you"
        self.tooltip = "Click to edit and resend"

    def on_click(self) -> None:
        app = self.app
        app.prompt._set(self.message_text)
        app.prompt.focus()
        app.notify("Copied into the prompt. Edit it and press Enter.", timeout=2)


class SourceRow(Static):
    """One retrieved passage. Click to expand it to the full chunk text."""

    PREVIEW = 420

    def __init__(self, head: Text, text: str) -> None:
        self.head = head
        self.full = " ".join(text.split())
        self.expanded = False
        super().__init__(self._content(), classes="source")
        if len(self.full) > self.PREVIEW:
            self.tooltip = "Click to expand"

    def _content(self) -> Text:
        long = len(self.full) > self.PREVIEW
        body = self.full if self.expanded or not long else self.full[:self.PREVIEW] + "…"
        more = ("  ▴ less" if self.expanded else "  ▾ more") if long else ""
        return Text.assemble(self.head, (more, "italic"), "\n", Text(body, style="dim"))

    def on_click(self) -> None:
        if len(self.full) <= self.PREVIEW:
            return
        self.expanded = not self.expanded
        self.update(self._content())
        self.tooltip = "Click to collapse" if self.expanded else "Click to expand"


class LoadEarlier(Static):
    """Shown above the oldest loaded message when the conversation has more."""

    def __init__(self, hidden: int) -> None:
        s = "s" if hidden != 1 else ""
        super().__init__(Text(f"↑ {hidden} earlier message{s} · click to load more"), classes="load-earlier")
        self.hidden = hidden

    def on_click(self) -> None:
        self.app.load_earlier()


class JumpBar(Static):
    """'New output below' bar while you are scrolled up. Click to jump."""

    def on_click(self) -> None:
        self.app.action_jump_bottom()


class ChatLog(VerticalScroll):
    """The conversation. Scrolling up by hand pauses auto-follow."""

    def on_mouse_scroll_up(self, event) -> None:
        self.app._user_scrolled()


class SuggestList(OptionList):
    """Matching slash commands; never takes focus away from the prompt."""

    can_focus = False


class SystemNote(Static):
    def __init__(self, text: str, error: bool = False) -> None:
        super().__init__(text, classes="note error" if error else "note", markup=False)


class AssistantMessage(Vertical):
    """Markdown answer, a one-line footer of real stats and the sources it used."""

    def __init__(self) -> None:
        super().__init__(classes="assistant")
        self.waiting = Static("", classes="waiting")
        self.waiting_stage: Optional[str] = None
        self.body = Markdown("", classes="answer")
        self.footer = Static("", classes="footer")
        self.sources: Optional[Collapsible] = None
        self.buffer = ""
        self.dirty = False

    def compose(self) -> ComposeResult:
        yield self.waiting
        yield self.body
        yield self.footer

    def append(self, token: str) -> None:
        self.buffer += token
        self.dirty = True

    def set_waiting(self, line: Optional[Text]) -> None:
        """The in-message loader shown until the first token arrives."""
        if line is None or self.buffer:
            self.waiting.display = False
        else:
            self.waiting.display = True
            self.waiting.update(line)

    def flush(self) -> None:
        if self.dirty:
            self.dirty = False
            self.waiting.display = False
            self.body.update(self.buffer + CARET if self.buffer else "")

    def finish(self, ans) -> None:
        """Render a final answer (an `Answer` or a stored message's meta namespace)."""
        self.dirty = False
        self.waiting.display = False
        self.body.update(ans.text)
        if ans.mode == "not_found":
            self.add_class("not-found")
        elif ans.mode == "extractive":
            self.add_class("degraded")
        plan = getattr(ans, "plan", {}) or {}
        searched = ""
        if plan.get("rewritten") and plan.get("standalone"):
            searched = f"\nsearched as: {plan['standalone']}"
        self.footer.update(Text(answer_footer(ans) + searched))
        ctx = getattr(ans, "context", []) or []
        if ctx and self.sources is None:
            cited = {c["number"] for c in (ans.citations or [])}
            rows = []
            for c in ctx:
                page = f" p.{c['page']}" if c.get("page") else ""
                tag = "cited" if c["number"] in cited else "context"
                score = f" · rerank {c['rerank_score']:.2f}" if c.get("rerank_score") is not None else ""
                head = Text(f"[{c['number']}] {c['source']}{page}", style="bold")
                head.append(f"  {tag}{score}", style="dim")
                rows.append(SourceRow(head, c["text"]))
            n_cited = len(cited)
            title = f"Sources · {n_cited} cited of {len(ctx)}" if ans.mode == "llm" else f"Passages · {len(ctx)}"
            self.sources = Collapsible(*rows, title=title, collapsed=True, classes="sources")
            self.mount(self.sources)


class ThinkingPanel(Vertical):
    """Real stage + timings. Visible only while the engine is working."""

    def compose(self) -> ComposeResult:
        yield Static("", id="stage-label")
        yield Static("", id="activity")
        yield Static("", id="timeline")
        yield Static("", id="stats")


# ----------------------------------------------------------------------------- app
class HybridRAGApp(App):
    TITLE = "hybrid-rag"
    CSS = """
    Screen { layout: vertical; background: $background; }
    #header { height: 1; padding: 0 1; background: $panel; color: $foreground; }
    #chat { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; scrollbar-gutter: stable;
            scrollbar-color: $secondary 40%; scrollbar-color-hover: $primary 70%;
            scrollbar-color-active: $primary; scrollbar-background: $background; }
    .load-earlier { width: 100%; content-align: center middle; color: $secondary; margin: 1 0 0 0; }
    .load-earlier:hover { color: $primary; text-style: bold; background: $surface; }
    #jump { height: 1; display: none; content-align: center middle; background: $panel; color: $primary;
            text-style: bold; }
    #jump.active { display: block; }
    #jump:hover { background: $primary 30%; }
    .waiting { color: $secondary; height: auto; }
    .user-msg:hover { border: round $primary 70%; }
    .source:hover { background: $surface; }
    .welcome { height: auto; align: center middle; padding: 2 0 1 0; }
    .welcome-text { width: 100%; content-align: center middle; color: $secondary; padding: 1 0 0 0; }
    .user-msg { margin: 1 0 0 0; padding: 0 1; border: round $secondary 40%; border-title-color: $secondary;
                border-title-align: left; height: auto; }
    .assistant { height: auto; margin: 1 0 0 0; padding: 0 1; border-left: thick $primary 60%; }
    .assistant.not-found { border-left: thick $warning; }
    .assistant.degraded { border-left: thick $error; }
    .answer { margin: 0; padding: 0; background: transparent; }
    .footer { color: $secondary; height: auto; }
    .sources { margin: 0; padding: 0; border: none; background: transparent; }
    .sources CollapsibleTitle { color: $secondary; padding: 0; }
    .source { padding: 0 0 1 2; height: auto; }
    .note { color: $secondary; margin: 1 0 0 0; height: auto; }
    .note.error { color: $error; }
    ThinkingPanel { height: 12; display: none; padding: 0 1; border-top: solid $secondary 30%; }
    ThinkingPanel.active { display: block; }
    #stage-label { height: 1; }
    #activity { height: 1; }
    #timeline { height: 8; color: $secondary; }
    #stats { height: 1; color: $secondary; }
    #suggest { height: auto; max-height: 9; display: none; padding: 0 1; border: none; background: $surface; }
    #suggest.active { display: block; }
    #suggest > .option-list--option-highlighted { background: $primary 25%; text-style: bold; }
    #suggest > .option-list--option-hover { background: $primary 15%; }
    PromptArea { height: auto; min-height: 3; max-height: 10; border: round $secondary 50%; padding: 0 1; }
    PromptArea:focus { border: round $primary; }
    #status { height: 1; padding: 0 1; background: $panel; color: $secondary; }
    """
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("ctrl+c", "ctrl_c", "Quit (press twice)", show=False, priority=True),
        Binding("ctrl+l", "clear_screen", "Clear", show=False),
        Binding("ctrl+s", "toggle_sources", "Sources", show=False, priority=True),
        Binding("f2", "toggle_theme", "Theme", show=False),
        Binding("ctrl+y", "copy_answer", "Copy answer", show=False, priority=True),
        Binding("pageup", "page_up", "Scroll up", show=False, priority=True),
        Binding("pagedown", "page_down", "Scroll down", show=False, priority=True),
        Binding("ctrl+home", "jump_top", "Top", show=False, priority=True),
        Binding("ctrl+end", "jump_bottom", "Latest", show=False, priority=True),
    ]

    def __init__(self, engine=None, engine_factory=None, sync_on_start: bool = True,
                 warmup: bool = True) -> None:
        super().__init__()
        self.engine = engine
        self._engine_factory = engine_factory
        self._sync_on_start = sync_on_start
        self._warmup = warmup
        self.router: Optional[CommandRouter] = None
        self.ready = False
        self._ctrl_c_at = -1e9
        self._panel_cache: dict = {}
        self.busy: Optional[str] = None  # None | "answer" | "index" | "start"
        self.stage: Optional[str] = None
        self.stage_started = 0.0
        self.run_started = 0.0
        self.stage_times: dict = {}
        self.stage_order: List[str] = []
        self.stats_line = ""
        self.notice = ""
        self.cancel_event: Optional[threading.Event] = None
        self.current: Optional[AssistantMessage] = None
        self.last_assistant: Optional[AssistantMessage] = None
        self.last_info = ""
        self.phase = 0.0
        self.progress: Optional[tuple] = None   # (done, total) from real indexing events
        self.follow = True                      # auto-scroll while the user is at the bottom
        self.unseen = False                     # new output arrived while scrolled up
        self._scrolled_at = 0.0
        self.suggest_active = False
        self.history_limit = HISTORY_PAGE
        for t in THEMES.values():
            self.register_theme(t)
        self.theme = "hybrid-dark"

    # -- layout ---------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static("", id="header")
        yield ChatLog(id="chat")
        yield JumpBar("↓ new output below · click or Ctrl+End to jump", id="jump")
        yield ThinkingPanel(id="thinking")
        yield SuggestList(id="suggest")
        yield PromptArea(id="prompt")
        yield Static("", id="status")

    def on_mount(self) -> None:
        self.prompt = self.query_one(PromptArea)
        self.chat = self.query_one("#chat", ChatLog)
        self.suggest = self.query_one("#suggest", SuggestList)
        self.panel = self.query_one(ThinkingPanel)
        self.prompt.focus()
        self.set_interval(1 / 15, self._tick)
        self._show_welcome(loading=True)
        self._refresh_chrome()
        if self.engine is None or self._sync_on_start:
            self._begin("start", "LOADING")
            self.run_worker(self._start_engine, thread=True, exclusive=True, group="engine")
        else:
            self._engine_ready(None)

    # -- startup ----------------------------------------------------------------------
    def _start_engine(self) -> None:
        try:
            if self.engine is None:
                self.engine = self._engine_factory()
            report = self.engine.start(sync=self._sync_on_start, progress=self._from_thread(self._on_index_event))
            if self._warmup and self.engine.index.size:
                self.call_from_thread(self._set_stats, "loading embedding and reranker models…")
                self.engine.warmup()
            self.call_from_thread(self._engine_ready, report)
        except Exception as exc:  # show the real error, keep the UI alive
            self.call_from_thread(self._engine_failed, exc)

    def _engine_ready(self, report) -> None:
        self.router = CommandRouter(self.engine)
        saved_theme = self.engine.db.get_state("theme") or self.engine.settings.theme
        self.theme = THEMES.get(saved_theme, DARK).name
        self.prompt.input_history = list(self.engine.db.get_state("input_history", []) or [])
        self.ready = True
        self._end()
        self._load_chat()
        for note in self.engine.recovery_notes:
            self._note(note)
        if report is not None:
            self._report_sync(report, quiet=True)
        if not self.engine.llm.configured():
            self._note("No LLM API key found, so answers will show the most relevant passages only. "
                       "Add a key to .env (see .env.example) and restart.", error=True)
        self._refresh_chrome()

    def _engine_failed(self, exc: Exception) -> None:
        self._end()
        self._note(f"Startup failed: {type(exc).__name__}: {exc}", error=True)
        self._refresh_chrome()

    def _from_thread(self, fn):
        return lambda ev: self.call_from_thread(fn, ev)

    # -- chat log ---------------------------------------------------------------------
    def _show_welcome(self, loading: bool = False) -> None:
        self.welcome_loading = loading
        text = ("Loading your documents…" if loading else
                "Ask anything about your documents.\n/help for commands  ·  /documents to see what is indexed")
        box = Vertical(Static(text, classes="welcome-text"), classes="welcome")
        self.chat.mount(box)
        fade_in(box, 0.4)

    def load_earlier(self) -> None:
        self.history_limit += HISTORY_PAGE
        self._load_chat(keep_limit=True, scroll="top")

    def _load_chat(self, keep_limit: bool = False, scroll: str = "end") -> None:
        self.chat.remove_children()
        self.current = self.last_assistant = None
        self.follow, self.unseen = True, False
        self._update_jump()
        if not keep_limit:
            self.history_limit = HISTORY_PAGE
        conv = self.engine.current_conversation()
        msgs = self.engine.store.messages(conv["id"], limit=self.history_limit)
        if not msgs:
            self._show_welcome()
            return
        total = len(self.engine.store.messages(conv["id"])) if len(msgs) >= self.history_limit else len(msgs)
        widgets = []
        if total > len(msgs):
            widgets.append(LoadEarlier(total - len(msgs)))
        for m in msgs:
            if m["role"] == "user":
                widgets.append(UserMessage(m["content"]))
            else:
                a = AssistantMessage()
                widgets.append(a)
                self.last_assistant = a
        self.chat.mount(*widgets)
        for m, w in zip(msgs, widgets):
            if isinstance(w, AssistantMessage):
                meta = dict(m["meta"] or {})
                meta.setdefault("mode", "llm")
                meta.setdefault("llm", {})
                meta.setdefault("total_ms", 0.0)
                meta.setdefault("retrieval", {})
                meta.setdefault("citations", [])
                meta.setdefault("citation_support", 0.0)
                w.finish(SimpleNamespace(text=m["content"], **meta))
        if scroll == "top":
            self.follow = False
            self.call_after_refresh(self.chat.scroll_home, animate=False)
        else:
            self.follow, self.unseen = True, False
            self.call_after_refresh(self.chat.scroll_end, animate=False)
        self._update_jump()

    def _remove_welcome(self) -> None:
        for w in self.chat.query(".welcome"):
            w.remove()

    def _mount(self, widget, fade: bool = True) -> None:
        """Add a widget to the chat, fade it in, and follow it if the user is at the bottom."""
        self._remove_welcome()
        self.chat.mount(widget)
        if fade:
            fade_in(widget)
        self._autoscroll()

    def _note(self, text: str, error: bool = False) -> None:
        self._mount(SystemNote(text, error))

    def _markdown_note(self, text: str, error: bool = False) -> None:
        self._mount(Markdown(text, classes="note error" if error else "note"))

    # -- scrolling --------------------------------------------------------------------
    def _near_bottom(self) -> bool:
        return self.chat.scroll_y >= self.chat.max_scroll_y - 1

    def _autoscroll(self) -> None:
        if self.follow:
            self.chat.scroll_end(animate=False)
        else:
            self.unseen = True
            self._update_jump()

    def _user_scrolled(self) -> None:
        self.follow = False
        self._scrolled_at = time.perf_counter()

    def _update_jump(self) -> None:
        self.query_one("#jump", JumpBar).set_class(self.unseen and not self.follow, "active")

    def action_page_up(self) -> None:
        self._user_scrolled()
        self.chat.scroll_page_up(animate=True, duration=0.15)

    def action_page_down(self) -> None:
        self._scrolled_at = time.perf_counter()
        self.chat.scroll_page_down(animate=True, duration=0.15)

    def action_jump_top(self) -> None:
        self._user_scrolled()
        self.chat.scroll_home(animate=True, duration=0.25)

    def action_jump_bottom(self) -> None:
        self.follow, self.unseen = True, False
        self._update_jump()
        self.chat.scroll_end(animate=True, duration=0.25)

    # -- input ------------------------------------------------------------------------
    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = self.prompt.text
        matches = suggestions(text) if text.startswith("/") and " " not in text.strip() else []
        box = self.suggest
        if matches:
            box.clear_options()
            box.add_options([Option(Text.assemble((c.ljust(12), "bold"), "  ", (d, "dim")), id=c)
                             for c, d in matches])
            box.highlighted = 0
            box.add_class("active")
            self.suggest_active = True
        else:
            box.remove_class("active")
            self.suggest_active = False

    def on_prompt_area_navigate(self, event: PromptArea.Navigate) -> None:
        box = self.suggest
        n = box.option_count
        if n:
            box.highlighted = ((box.highlighted or 0) + event.delta) % n

    def _complete(self, index: Optional[int] = None) -> bool:
        box = self.suggest
        if not self.suggest_active or not box.option_count:
            return False
        idx = box.highlighted if index is None else index
        option = box.get_option_at_index(idx or 0)
        self.prompt._set(f"{option.id} ")
        self.prompt.focus()
        return True

    def on_prompt_area_completion(self, event: PromptArea.Completion) -> None:
        self._complete()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list is self.suggest:
            self._complete(event.option_index)

    def on_prompt_area_submitted(self, event: PromptArea.Submitted) -> None:
        text = event.text
        if (text.startswith("/") and " " not in text and text.lower() not in COMMANDS
                and text.lower() not in ALIASES and self._complete()):
            return   # Enter on a partial command completes it, like Tab
        if text.startswith("/"):
            if self.busy and text.split()[0] not in ("/quit", "/exit", "/help", "/q"):
                self._note("Busy. Press Esc to cancel first, or wait for it to finish.")
                return
            self._accept_input(text)
            self._run_command(text)
            return
        if not self.ready:
            self._note("Still loading the index. Your question is kept in the box.")
            return
        if self.busy:
            self._note("Still answering the previous question. Press Esc to cancel it.")
            return
        self._accept_input(text)
        self._ask(text)

    def _accept_input(self, text: str) -> None:
        self.prompt.remember(text)
        self.prompt.text = ""
        if self.engine is not None:
            self.engine.db.set_state("input_history", self.prompt.input_history)

    # -- commands ---------------------------------------------------------------------
    def _run_command(self, line: str) -> None:
        if self.router is None:
            if line.split()[0] in ("/quit", "/exit", "/q"):
                self.exit()
            else:
                self._note("Still starting up. Try again in a moment.")
            return
        res: CommandResult = self.router.run(line)
        self._apply_result(res)

    def _apply_result(self, res: CommandResult) -> None:
        if res.action == "quit":
            self.exit()
            return
        if res.action == "clear_screen":
            self.action_clear_screen()
            return
        if res.action == "theme":
            self.action_toggle_theme(res.data.get("theme"))
            return
        if res.action == "copy":
            self.action_copy_answer()
            return
        if res.action == "ask":
            if not self.ready:
                self._note("Still loading the index. Try again in a moment.")
                return
            self._ask(res.data["question"], force_web=bool(res.data.get("force_web")))
            return
        if res.action == "reload_chat":
            self._load_chat()
        if res.text:
            self._markdown_note(res.text, res.error)
        if res.action == "sync":
            self._begin("index", "INDEXING")
            self.run_worker(self._sync_worker, thread=True, exclusive=True, group="engine")
        self._refresh_chrome()

    def _sync_worker(self) -> None:
        try:
            report = self.engine.sync(progress=self._from_thread(self._on_index_event))
            self.call_from_thread(self._sync_done, report, None)
        except Exception as exc:
            self.call_from_thread(self._sync_done, None, exc)

    def _sync_done(self, report, exc) -> None:
        self._end()
        if exc is not None:
            self._note(f"Sync failed: {type(exc).__name__}: {exc}", error=True)
        else:
            self._report_sync(report)
        self._refresh_chrome()

    def _report_sync(self, report, quiet: bool = False) -> None:
        if quiet and not report.changed and not report.failed and not report.duplicates:
            return
        parts = [f"Index: {report.summary()}."]
        for name, err in report.failed:
            parts.append(f"Failed: {name}: {err}")
        for name, dup in report.duplicates:
            parts.append(f"Skipped duplicate: {name} (same content as {dup})")
        self._note("\n".join(parts), error=bool(report.failed))

    # -- asking -----------------------------------------------------------------------
    def _ask(self, question: str, force_web: bool = False) -> None:
        self.follow, self.unseen = True, False
        self._update_jump()
        self._mount(UserMessage(question))
        self.current = AssistantMessage()
        self._mount(self.current)
        self.cancel_event = threading.Event()
        self._begin("answer", None)
        cid = self.engine.current_conversation()["id"]
        cancel = self.cancel_event
        self.run_worker(lambda: self._ask_worker(question, cid, cancel, force_web), thread=True, group="ask")

    def _ask_worker(self, question: str, cid: str, cancel: threading.Event, force_web: bool = False) -> None:
        from core.rag_engine import QueryCancelled

        try:
            ans = self.engine.ask(question, conversation_id=cid, cancel=cancel, force_web=force_web,
                                  on_event=self._from_thread(self._on_engine_event))
        except QueryCancelled:
            self.call_from_thread(self._answer_cancelled)
            return
        except Exception as exc:
            self.call_from_thread(self._answer_failed, exc)
            return
        self.call_from_thread(self._answer_done, ans)
        if self.engine.memory.needs_summary(cid):
            self.call_from_thread(self._set_info, "summarizing older messages…")
            summary = self.engine.maybe_summarize(cid)
            self.call_from_thread(self._set_info, "older messages summarized" if summary else "")

    def _on_engine_event(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "stage":
            self._set_stage(ev["stage"])
        elif t == "plan":
            bits = []
            if ev.get("rewritten"):
                bits.append(f"rewritten: {ev['standalone']}")
            if ev.get("decomposed"):
                bits.append(f"{len(ev['queries'])} sub-queries")
            if ev.get("expansions"):
                bits.append("expanded: " + ", ".join(f"{a} = {b}" for a, b in list(ev["expansions"].items())[:3]))
            self._set_stats("  ·  ".join(bits) or f"{len(ev.get('queries', []))} search quer{'y' if len(ev.get('queries', [])) == 1 else 'ies'}")
        elif t == "retrieval":
            s = ev["stats"]
            bits = [f"{s.get('candidates', 0)} candidates"]
            if s.get("near_duplicates_removed"):
                bits.append(f"{s['near_duplicates_removed']} duplicates removed")
            if s.get("reranked"):
                bits.append(f"{s['reranked']} reranked")
            bits.append(f"{s.get('returned', 0)} kept from {s.get('sources', 0)} source(s)")
            self._set_stats("  ·  ".join(bits))
        elif t == "context":
            s = ev["stats"]
            top = s.get("top_rerank_score")
            bits = [f"{len(ev.get('sources', []))} passages", f"{s.get('context_tokens', 0)} context tokens"]
            if top is not None:
                bits.append(f"best match {top:.2f}")
            self._set_stats("  ·  ".join(bits))
        elif t == "token" and self.current is not None:
            if self.stage != "GENERATING RESPONSE":
                self._set_stage("GENERATING RESPONSE")
            self.current.append(ev["text"])
        elif t == "reset" and self.current is not None:
            self.current.buffer = ""
            self.current.dirty = True
            self.notice = ev.get("reason", "stream restarted")
        elif t == "retry":
            self.notice = f"{ev.get('provider')} retry {ev.get('attempt')}: {ev.get('reason', '')}"[:120]
        elif t == "web_search":
            if self.stage != "SEARCHING THE WEB":
                self._set_stage("SEARCHING THE WEB")
            why = "documents look weak, " if ev.get("reason") == "fallback" else ""
            self._set_stats(f"🌐 {why}searching the web for \"{ev.get('query', '')}\""[:160])
        elif t == "web_results":
            if ev.get("error"):
                self.notice = f"web search failed: {ev['error']}"[:120]
            else:
                dropped = ev.get("dropped") or {}
                gone = ", ".join(f"{n} {why}" for why, n in dropped.items())
                self._set_stats(f"🌐 web: kept {ev.get('results', 0)} of {ev.get('received', 0)} "
                                f"in {ev.get('ms', 0) / 1000:.1f}s" + (f"  ·  dropped {gone}" if gone else ""))
        elif t == "fallback":
            self.notice = f"{ev.get('from')} failed ({ev.get('reason', '')[:60]}), switched to {ev.get('to')}"
            self._note(f"Provider fallback: {self.notice}")

    def _answer_done(self, ans) -> None:
        if self.current is not None:
            self.current.finish(ans)
            self.last_assistant = self.current
        self.current = None
        tok = (ans.llm.get("prompt_tokens") or 0) + (ans.llm.get("completion_tokens") or 0)
        self.last_info = f"last {ans.total_ms / 1000:.1f}s" + (f" · {tok:,} tok" if tok else "")
        self._end()
        self._autoscroll()
        self._refresh_chrome()

    def _answer_cancelled(self) -> None:
        if self.current is not None:
            self.current.set_waiting(None)
            self.current.body.update("_Cancelled. Nothing from this question was saved._")
            self.current.add_class("degraded")
        self.current = None
        self._end()
        self._refresh_chrome()

    def _answer_failed(self, exc: Exception) -> None:
        if self.current is not None:
            self.current.remove()
        self.current = None
        self._end()
        self._note(f"Could not answer: {type(exc).__name__}: {exc}", error=True)
        self._refresh_chrome()

    # -- indexing progress ------------------------------------------------------------
    def _on_index_event(self, ev: dict) -> None:
        stage = ev.get("stage", "")
        if self.busy == "start" and self.stage != "INDEXING":
            self._set_stage("INDEXING")   # a file changed: the startup check turned into a real sync
        if isinstance(ev.get("n"), int) and isinstance(ev.get("total"), int) and ev["total"]:
            self.progress = (ev["n"], ev["total"])
        elif isinstance(ev.get("done"), int) and isinstance(ev.get("total"), int) and ev["total"]:
            self.progress = (ev["done"], ev["total"])
        if ev.get("file"):
            self._set_stats(f"{stage} {ev['file']}  ({ev.get('n', '?')}/{ev.get('total', '?')})")
        elif stage:
            extra = f" {ev['done']}/{ev['total']}" if "done" in ev and "total" in ev else ""
            self._set_stats(f"{stage}{extra}")

    # -- thinking state ---------------------------------------------------------------
    def _begin(self, kind: str, stage: Optional[str]) -> None:
        self.busy = kind
        self.run_started = time.perf_counter()
        self.stage_times, self.stage_order = {}, []
        self.stats_line, self.notice = "", ""
        self.stage = None
        self.progress = None
        self._panel_cache = {}
        if stage:
            self._set_stage(stage)
        if not self.panel.has_class("active"):
            self.panel.add_class("active")
            fade_in(self.panel, 0.2)
        self._refresh_chrome()

    def _set_stage(self, stage: str) -> None:
        now = time.perf_counter()
        if self.stage:
            self.stage_times[self.stage] = self.stage_times.get(self.stage, 0.0) + (now - self.stage_started)
        self.stage, self.stage_started = stage, now
        if stage not in self.stage_order:
            self.stage_order.append(stage)
        self._render_panel()

    def _set_stats(self, line: str) -> None:
        self.stats_line = line
        self._render_panel()

    def _set_info(self, line: str) -> None:
        self.notice = line
        self._refresh_chrome()

    def _end(self) -> None:
        self.busy = None
        self.stage = None
        self.panel.remove_class("active")

    def _render_panel(self) -> None:
        if not self.busy:
            return
        now = time.perf_counter()
        color = self.current_theme.primary
        stage = self.stage or "UNDERSTANDING QUERY"
        # the two ticking lines are fixed height: repaint only, no relayout per frame
        self.query_one("#stage-label", Static).update(self._loader_line(stage, now), layout=False)
        activity = self.query_one("#activity", Static)
        if self.busy == "answer":
            width = max(10, min(72, self.panel.size.width - 22))
            act = bar(width, color, phase=self.phase)
            if self.current is not None and self.current.buffer:
                act.append(f"  {len(self.current.buffer.split())} words streamed", style="dim")
            if not activity.display:
                activity.display = True
            activity.update(act, layout=False)
        elif activity.display:   # indexing: just the spinner line, with the real file count in it
            activity.display = False
        tl = Text()
        if self.busy == "answer":
            web = "SEARCHING THE WEB" in self.stage_order or getattr(self.engine, "web_available", False)
            stages = PIPELINE_WEB if web else PIPELINE
        else:
            stages = tuple(x for x in ("LOADING", "INDEXING") if x in self.stage_order) or ("INDEXING",)
        seen = [stages.index(x) for x in self.stage_order if x in stages]
        furthest = max(seen) if seen else -1
        for s in stages:
            if s == self.stage:
                tl.append(f"● {s}", style="bold")
                tl.append(f"  {now - self.stage_started:.1f}s\n")
            elif s in self.stage_times:
                tl.append(f"✓ {s}", style="dim")
                tl.append(f"  {self.stage_times[s] * 1000:.0f} ms\n", style="dim")
            elif self.busy == "answer" and stages.index(s) < furthest:
                tl.append(f"– {s}  skipped\n", style="dim italic")
            else:
                tl.append(f"  {s}\n", style="dim")
        self._update_if_changed("#timeline", tl)
        stats = self.stats_line + (f"   ⚠ {self.notice}" if self.notice else "")
        self._update_if_changed("#stats", Text(stats, no_wrap=True, overflow="ellipsis"))

    def _update_if_changed(self, selector: str, content: Text) -> None:
        """Skip the update (and the relayout it costs) when nothing visible changed."""
        key = content.plain
        old = self._panel_cache.get(selector)
        if old != key:
            self._panel_cache[selector] = key
            # relayout only when the number of lines changed
            same_height = old is not None and old.count("\n") == key.count("\n")
            self.query_one(selector, Static).update(content, layout=not same_height)

    def _loader_line(self, stage: str, now: float) -> Text:
        label = Text()
        label.append(f"{SPINNER[int(self.phase / 0.12) % len(SPINNER)]} ", style=f"bold {self.current_theme.primary}")
        label.append(STAGE_VERB.get(stage, stage.title()) + "…", style="bold")
        label.append(f"   {stage}", style="dim")
        if self.busy != "answer" and self.progress:
            done, total = self.progress
            label.append(f"   {done}/{total} files", style="dim")
        label.append(f"   {now - self.run_started:5.1f}s", style="bold")
        return label

    def _tick(self) -> None:
        if not self.follow and time.perf_counter() - self._scrolled_at > 0.6 and self._near_bottom():
            self.follow, self.unseen = True, False      # scrolled back down by hand
            self._update_jump()
        if self.current is not None:
            was_dirty = self.current.dirty
            self.current.flush()
            if was_dirty:
                self._autoscroll()
        if not self.busy:
            return
        self.phase += 0.12
        if self.current is not None and not self.current.buffer:
            stage = self.stage or "UNDERSTANDING QUERY"
            if self.current.waiting_stage != stage:
                self.current.waiting_stage = stage
                self.current.set_waiting(Text(STAGE_VERB.get(stage, stage.title()) + "…", style="italic dim"))
        self._render_panel()
        if int(self.phase * 10) % 10 == 0:
            self._refresh_chrome()

    # -- chrome -----------------------------------------------------------------------
    def _refresh_chrome(self) -> None:
        header = Text()
        header.append(" ◍ hybrid-rag", style="bold")
        status = self.query_one("#status", Static)
        if self.engine is None or not self.ready:
            header.append("   starting…", style="dim")
            self.query_one("#header", Static).update(header)
            status.update(Text(" ● STARTING" + (f"   {self.stats_line}" if self.stats_line else ""), no_wrap=True))
            return
        conv = self.engine.current_conversation()
        st = self.engine.status()
        header.append(f"   {conv['title']}", style="")
        web = "   web on" if st.get("web_search") == "on" else ""
        right = f"{st['provider'] or 'no provider'} · {st['model'] or 'extractive only'}   {st['documents']} docs · {st['chunks']} chunks{web} "
        width = max(0, self.size.width - len(header.plain) - len(right) - 1)
        header.append(" " * width)
        header.append(right, style="dim")
        self.query_one("#header", Static).update(header)

        o = self.engine.opts
        state = {"answer": f"● {self.stage or 'WORKING'}", "index": "● INDEXING",
                 "start": f"● {self.stage or 'STARTING'}"}.get(
            self.busy or "", "○ READY")
        rer = f"rerank {o.rerank_weight:g}" if o.rerank else "rerank off"
        bits = [state, f"top-{o.top_k} · {o.fusion} · {rer}"]
        if self.last_info:
            bits.append(self.last_info)
        if self.notice and not self.busy:
            bits.append(self.notice)
        bits.append("esc cancel · pgup/pgdn scroll" if self.busy else
                    "/help · ctrl+s sources · ctrl+y copy · ctrl+c ×2 quit")
        status.update(Text(" " + "   ".join(bits), no_wrap=True, overflow="ellipsis"))

    def on_resize(self, event: events.Resize) -> None:
        self._refresh_chrome()

    # -- actions ----------------------------------------------------------------------
    CTRL_C_WINDOW = 2.0   # seconds within which a second Ctrl+C quits

    def action_ctrl_c(self) -> None:
        """First Ctrl+C cancels a running answer and arms quit; a second one
        within CTRL_C_WINDOW seconds exits. Ctrl+Q still quits at once."""
        now = time.monotonic()
        if now - self._ctrl_c_at <= self.CTRL_C_WINDOW:
            self.exit()
            return
        self._ctrl_c_at = now
        if self.busy == "answer":
            self.action_cancel()
        self.notify("Press Ctrl+C again to quit.", timeout=self.CTRL_C_WINDOW)

    def action_cancel(self) -> None:
        if self.busy == "answer" and self.cancel_event is not None:
            self.cancel_event.set()
            self.notice = "cancelling…"
            self._render_panel()

    def action_clear_screen(self) -> None:
        if self.busy == "answer":
            self.notify("Wait for the answer to finish (or press Esc) before clearing.")
            return
        self.chat.remove_children()
        self.current = self.last_assistant = None

    def action_toggle_sources(self) -> None:
        target = self.last_assistant
        if target is not None and target.sources is not None:
            target.sources.collapsed = not target.sources.collapsed
            target.scroll_visible()
        else:
            self.notify("No sources to show yet.", timeout=2)

    def action_toggle_theme(self, name: Optional[str] = None) -> None:
        names = list(THEMES)
        if name is None:
            current = next((k for k, t in THEMES.items() if t.name == self.theme), "dark")
            name = names[(names.index(current) + 1) % len(names)]
        self.theme = THEMES[name].name
        if self.engine is not None:
            self.engine.db.set_state("theme", name)
        self.notify(f"Theme: {name}", timeout=1.5)
        self._refresh_chrome()

    def action_copy_answer(self) -> None:
        target = self.last_assistant
        text = str(target.body.source) if target is not None else ""
        if not text.strip():
            self.notify("No answer to copy yet.", timeout=2)
            return
        self.copy_to_clipboard(text)
        self.notify("Copied the last answer.", timeout=2)


def run_app(engine=None, engine_factory=None, sync_on_start: bool = True) -> None:
    HybridRAGApp(engine=engine, engine_factory=engine_factory, sync_on_start=sync_on_start).run()
