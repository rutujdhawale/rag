"""
scripts/screenshots.py

Regenerate the README screenshots from the real app: the real index, the real
models and the configured LLM provider. Nothing is mocked; the SVGs show what a
user sees at those moments.

    python scripts/screenshots.py "What is the difference between TCP and UDP?"

The shipped screenshots were made from a separate folder holding only the three
sample PDFs, so no personal documents appear in them:

    DATA_DIR=./eval_data STORAGE_DIR=/tmp/shots/store INDEX_DIR=/tmp/shots/idx \
        SCREENSHOT_SYNC=1 python scripts/screenshots.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if sys.platform == "win32":
    sys.modules.setdefault("torchvision", None)
    sys.modules.setdefault("torchaudio", None)

from core.config import Settings  # noqa: E402
from core.logging_setup import configure_logging  # noqa: E402
from core.rag_engine import RAGEngine  # noqa: E402
from ui.app import HybridRAGApp  # noqa: E402

OUT = ROOT / "assets"


async def main(question: str) -> None:
    s = Settings.from_env()
    configure_logging(s.log_dir)
    engine = RAGEngine(s)
    engine.start(sync=os.environ.get("SCREENSHOT_SYNC") == "1")
    engine.warmup()
    engine.new_conversation("Screenshot demo")
    app = HybridRAGApp(engine=engine, sync_on_start=False, warmup=False)
    async with app.run_test(size=(118, 42)) as pilot:
        while not app.ready:
            await pilot.pause(0.1)
        while not app.chat.query(".welcome"):  # the welcome view mounts after the chat is (re)loaded
            await pilot.pause(0.1)
        await pilot.pause(1.0)
        app.save_screenshot(str(OUT / "tui-welcome.svg"))
        app.prompt.text = question
        await pilot.press("enter")
        shot_thinking = False
        while app.busy:
            await pilot.pause(0.1)
            if not shot_thinking and app.stage in ("RERANKING CONTEXT", "GENERATING RESPONSE"):
                await pilot.pause(0.3)
                app.save_screenshot(str(OUT / "tui-thinking.svg"))
                shot_thinking = True
        await pilot.pause(2.0)
        app.chat.scroll_end(animate=False)
        await pilot.pause(0.5)
        app.save_screenshot(str(OUT / "tui-answer.svg"))
        app.action_toggle_theme("teal")
        await pilot.pause(0.5)
        app.save_screenshot(str(OUT / "tui-answer-teal.svg"))
        app.action_toggle_theme("dark")
        await pilot.pause(0.3)
        await pilot.press("ctrl+s")
        await pilot.pause(1.0)
        app.chat.scroll_end(animate=False)
        await pilot.pause(0.5)
        app.save_screenshot(str(OUT / "tui-sources.svg"))
        app.prompt.text = "/help"
        await pilot.press("enter")
        await pilot.pause(0.5)
        app.save_screenshot(str(OUT / "tui-help.svg"))
        app.prompt.text = "/theme light"
        await pilot.press("enter")
        app.prompt.text = "/documents"
        await pilot.press("enter")
        await pilot.pause(0.5)
        app.save_screenshot(str(OUT / "tui-documents-light.svg"))
        app.prompt.text = "/theme dark"
        await pilot.press("enter")
    engine.delete_conversation(engine.current_conversation()["id"])
    engine.db.set_state("theme", "dark")
    print("saved to", OUT)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "What is the difference between TCP and UDP?"))
