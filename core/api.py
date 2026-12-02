"""
core/api.py

Optional JSON API over the same RAGEngine the terminal UI uses (no web UI).

    GET  /health            engine status and index integrity
    POST /query {"question": "...", "conversation_id": "optional"}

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
            with lock:  # the engine answers one question at a time
                ans = engine.ask(question, conversation_id=cid, persist=bool(cid))
            self._send({"answer": ans.text, "mode": ans.mode, "citations": ans.citations,
                        "llm": ans.llm, "stage_ms": ans.stage_ms, "total_ms": ans.total_ms})

    return Handler


def serve(engine: RAGEngine, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(engine, threading.Lock()))
    return server
