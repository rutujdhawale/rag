"""
core/api.py

Optional JSON API over the same RAGEngine the terminal UI uses (no web UI).

    GET  /health            engine status and index integrity
    POST /query {"question": "...", "conversation_id": "optional", "stream": false, "web": false}

With "stream": true the reply is Server-Sent Events: `stage`, `token`, `web_search`,
`web_results` and `fallback` events as they happen, then one `done` event with the
same JSON a non-streamed call returns. "web": true searches the web even when the
documents answer (needs TAVILY_API_KEY).

Binds to 127.0.0.1 by default. Answers from the API are not saved to any
conversation unless a conversation_id is given.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core.rag_engine import RAGEngine

logger = logging.getLogger(__name__)
MAX_BODY = 64 * 1024


def make_handler(engine: RAGEngine, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, data: dict, code: int = 200) -> None:
            body = json.dumps(data, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # route to our log file, not stderr
            logger.info("api %s", fmt % args)

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health"):
                status = engine.status()
                status["integrity"] = engine.index.integrity_check()
                status["providers"] = engine.llm.configured()
                self._send(status)
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            if self.path.rstrip("/") != "/query":
                self._send({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                self._send({"error": "body required (max 64 KB)"}, 400)
                return
            try:
                payload = json.loads(self.rfile.read(length))
                question = str(payload["question"]).strip()
            except (ValueError, KeyError, TypeError):
                self._send({"error": 'expected JSON {"question": "..."}'}, 400)
                return
            if not question:
                self._send({"error": "question is empty"}, 400)
                return
            cid = payload.get("conversation_id")
            web = bool(payload.get("web"))
            if web and not engine.web_available:
                self._send({"error": "web search is unavailable (set TAVILY_API_KEY and turn it on)"}, 400)
                return
            if payload.get("stream"):
                self._stream(question, cid, web)
                return
            with lock:  # the engine answers one question at a time
                ans = engine.ask(question, conversation_id=cid, persist=bool(cid), force_web=web)
            self._send(_result(ans))

        def _stream(self, question, cid, web) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def sse(event: str, data: dict) -> None:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def on_event(ev: dict) -> None:
                if ev.get("type") in STREAM_EVENTS:
                    sse(ev["type"], {k: v for k, v in ev.items() if k != "type"})

            try:
                with lock:
                    ans = engine.ask(question, conversation_id=cid, persist=bool(cid), force_web=web,
                                     on_event=on_event)
                sse("done", _result(ans))
            except (BrokenPipeError, ConnectionResetError):
                logger.info("api stream closed by the client")
            except Exception as exc:
                logger.exception("api stream failed")
                try:
                    sse("error", {"error": f"{type(exc).__name__}: {exc}"})
                except OSError:
                    pass

    return Handler


STREAM_EVENTS = ("stage", "token", "reset", "web_search", "web_results", "fallback", "retry")


def _result(ans) -> dict:
    return {"answer": ans.text, "mode": ans.mode, "citations": ans.citations, "llm": ans.llm,
            "web": ans.web, "stage_ms": ans.stage_ms, "total_ms": ans.total_ms}


def serve(engine: RAGEngine, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(engine, threading.Lock()))
    return server
