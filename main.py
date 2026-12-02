"""
main.py

Terminal entry point for the Hybrid RAG research assistant.

    python main.py                   # Textual TUI (default)
    python main.py -q "question"     # one answer printed to the terminal
    python main.py --check           # index, integrity and provider status
    python main.py --rebuild         # re-index every document from scratch
    python main.py --no-sync         # open the TUI without scanning ./data first
    python main.py --serve           # local JSON API on the same engine (127.0.0.1)
    python main.py --classic         # the original Rich shell (teal look, legacy pipeline)
"""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Keep transformers from importing broken optional torch extensions on Windows.
    sys.modules.setdefault("torchvision", None)
    sys.modules.setdefault("torchaudio", None)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402


def _engine():
    from core.config import Settings
    from core.logging_setup import configure_logging
    from core.rag_engine import RAGEngine

    settings = Settings.from_env()
    configure_logging(settings.log_dir)
    return RAGEngine(settings)


def _progress_printer(console):
    def on(ev: dict) -> None:
        if ev.get("file") and ev.get("stage") in ("load", "embed"):
            console.print(f"[dim]  {ev['stage']:<6} {ev['file']} ({ev.get('n', '?')}/{ev.get('total', '?')})[/dim]")
    return on


def cmd_query(question: str, no_sync: bool, stream: bool = True, web: bool = False) -> int:
    from rich.console import Console
    from rich.markdown import Markdown

    from ui.commands import answer_footer

    console = Console()
    engine = _engine()
    report = engine.start(sync=not no_sync, progress=_progress_printer(console))
    if report is not None and (report.changed or report.failed):
        console.print(f"[dim]Index: {report.summary()}[/dim]")

    streamed = {"text": ""}

    def end_stream() -> None:
        if streamed["text"]:
            print(flush=True)

    def on_event(ev: dict) -> None:
        t = ev["type"]
        if t == "token" and stream:
            if not streamed["text"]:
                console.print()
            streamed["text"] += ev["text"]
            print(ev["text"], end="", flush=True)   # tokens as they arrive
            return
        if t == "reset" and streamed["text"]:
            end_stream()
            streamed["text"] = ""
            console.print(f"[dim]({ev.get('reason', 'restarted')})[/dim]")
        elif t == "stage":
            end_stream()
            console.print(f"[dim]● {ev['stage']}[/dim]")
        elif t == "web_search":
            console.print(f"[cyan]  🌐 searching the web: {ev.get('query', '')}[/cyan]")
        elif t == "web_results":
            if ev.get("error"):
                console.print(f"[yellow]  web search failed: {ev['error']}[/yellow]")
            else:
                gone = ", ".join(f"{n} {why}" for why, n in (ev.get("dropped") or {}).items())
                console.print(f"[cyan]  kept {ev.get('results', 0)} of {ev.get('received', 0)} web results"
                              + (f" (dropped {gone})" if gone else "") + "[/cyan]")
        elif t == "fallback":
            console.print(f"[yellow]Provider fallback: {ev.get('from')} → {ev.get('to')} ({ev.get('reason', '')})[/yellow]")

    ans = engine.ask(question, on_event=on_event, persist=False, force_web=web)
    end_stream()
    # The streamed text is the raw model output; print the final version when it differs
    # (citations repaired, NOT_FOUND turned into a message) or when nothing was streamed.
    import re

    def same(a: str, b: str) -> bool:
        return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)

    repaired = ans.mode != "llm" or ans.invalid_citations or ans.auto_cited or ans.pruned_citations
    if not streamed["text"] or (repaired and not same(streamed["text"], ans.text)):
        if streamed["text"]:
            console.print("[dim]── final answer (citations checked) ──[/dim]")
        console.print()
        console.print(Markdown(ans.text))
    if ans.citations:
        console.print()
        for c in ans.citations:
            page = f", page {c['page']}" if c.get("page") else ""
            console.print(f"[bold][{c['number']}][/bold] {c['source']}{page}")
    console.print(f"\n[dim]{answer_footer(ans)}[/dim]")
    return 0 if ans.mode != "extractive" else 2


def cmd_check(rebuild: bool = False) -> int:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    engine = _engine()
    if rebuild:
        engine.db.delete_state("index_text_signature")  # forces every file to be re-chunked
    report = engine.start(sync=True, progress=_progress_printer(console))
    console.print(f"Index: {report.summary()}")
    for name, err in report.failed:
        console.print(f"[red]Failed: {name}: {err}[/red]")
    st = engine.status()
    integ = engine.index.integrity_check()
    t = Table(title="Hybrid RAG status", show_header=False)
    t.add_row("Documents", f"{st['documents']} indexed, {st['failed']} failed")
    t.add_row("Chunks / vectors", f"{integ['chunks']} / {integ['vectors']}")
    t.add_row("Integrity", "ok" if integ["ok"] else "; ".join(integ["problems"]))
    t.add_row("Providers with keys", ", ".join(engine.llm.configured()) or "none (extractive answers only)")
    t.add_row("Primary", f"{st['provider'] or '-'} · {st['model'] or '-'}")
    o = engine.opts
    t.add_row("Retrieval", f"top-{o.top_k}, {o.fusion}, rerank {'w=' + format(o.rerank_weight, 'g') if o.rerank else 'off'}")
    console.print(t)
    return 0 if integ["ok"] and not report.failed else 1


def cmd_serve(host: str, port: int, no_sync: bool) -> int:
    from core.api import serve

    engine = _engine()
    engine.start(sync=not no_sync)
    engine.warmup()
    server = serve(engine, host, port)
    print(f"Hybrid RAG API on http://{host}:{port}  (GET /health, POST /query). Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Hybrid RAG research assistant (terminal)")
    p.add_argument("-q", "--query", help="answer one question and exit")
    p.add_argument("--check", action="store_true", help="sync, then print index/integrity/provider status")
    p.add_argument("--rebuild", action="store_true", help="re-chunk and re-index every document, then exit")
    p.add_argument("--no-sync", action="store_true", help="skip scanning the data folder at startup")
    p.add_argument("--no-stream", action="store_true", help="with -q: print the answer only when it is complete")
    p.add_argument("--web", action="store_true", help="with -q: search the web even if the documents answer")
    p.add_argument("--classic", action="store_true",
                   help="run the original Rich shell (legacy LangGraph pipeline, its own index)")
    p.add_argument("--serve", action="store_true", help="serve a local JSON API on the same engine")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    from core.config import ConfigError

    try:
        if args.classic:
            from ui.tui import run_tui
            run_tui(force_rebuild=args.rebuild, single_query=args.query)
            return 0
        if args.rebuild or args.check:
            return cmd_check(rebuild=args.rebuild)
        if args.query:
            return cmd_query(args.query, args.no_sync, stream=not args.no_stream, web=args.web)
        if args.serve:
            return cmd_serve(args.host, args.port, args.no_sync)
        from ui.app import run_app
        run_app(engine_factory=_engine, sync_on_start=not args.no_sync)
        return 0
    except ConfigError as exc:
        print(f"Configuration error: {exc}\nFix .env (see .env.example).", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
