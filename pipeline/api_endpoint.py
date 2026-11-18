"""
pipeline/api_endpoint.py

Lightweight REST API server for Hybrid RAG:
- GET  /health   -> Check health of vectorstore, BM25, and LLMs
- GET  /check    -> Same as /health
- POST /query    -> Execute hybrid search and return answer + citations
- GET  /eval     -> Run/return Recall@K retrieval benchmark metrics

Run:
    python -m pipeline.api_endpoint --port 8000
    python main.py --serve
"""

import os
import sys
import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Optional

from pipeline.diagnostic import run_system_diagnostics

logger = logging.getLogger(__name__)


class HybridRAGRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Hybrid RAG diagnostic and query endpoints."""

    def _send_json(self, data: dict, status_code: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path in ("/health", "/check", ""):
            diagnostics = run_system_diagnostics()
            overall_status = "ok" if all(d["status"] != "FAIL" for d in diagnostics) else "degraded"
            self._send_json({
                "service": "Hybrid RAG Engine",
                "status": overall_status,
                "endpoints": {
                    "health": "/health",
                    "query": "/query",
                    "eval": "/eval",
                },
                "diagnostics": diagnostics,
            })
            return

        elif path == "/eval":
            try:
                from evaluation.eval_retrieval import load_eval_dataset
                dataset = load_eval_dataset()
                self._send_json({
                    "status": "ok",
                    "evaluation_dataset_size": len(dataset),
                    "metrics_supported": ["Recall@1", "Recall@3", "Recall@5", "MRR", "Keyword Coverage"],
                    "note": "Run 'python -m evaluation.eval_retrieval' for full evaluation report.",
                })
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status_code=500)
            return

        self._send_json({"error": "Endpoint not found", "path": self.path}, status_code=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/query":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length == 0:
                self._send_json({"error": "Empty request body"}, status_code=400)
                return

            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                payload = json.loads(raw_body)
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON"}, status_code=400)
                return

            question = payload.get("query") or payload.get("question")
            if not question:
                self._send_json({"error": "Missing 'query' parameter"}, status_code=400)
                return

            from ui.tui import load_tui_pipeline, execute_query
            try:
                vs, bm25, chunks = load_tui_pipeline()
                answer, docs, telem = execute_query(
                    question=question,
                    vectorstore=vs,
                    bm25=bm25,
                    chunks=chunks,
                )
                sources = [
                    {
                        "source": doc.metadata.get("source", "unknown"),
                        "chunk_index": doc.metadata.get("chunk_index"),
                        "page": doc.metadata.get("page"),
                        "snippet": doc.page_content[:200],
                    }
                    for doc in docs
                ]
                self._send_json({
                    "query": question,
                    "answer": answer,
                    "sources": sources,
                    "telemetry": telem,
                })
            except Exception as e:
                self._send_json({"error": str(e)}, status_code=500)
            return

        self._send_json({"error": "Endpoint not found", "path": self.path}, status_code=404)

    def log_message(self, format, *args):
        # Clean logging for HTTP endpoints
        sys.stderr.write(f"[{self.log_date_time_string()}] API {format % args}\n")


def start_server(host: str = "127.0.0.1", port: int = 8000):
    """Starts the REST endpoint server."""
    server = HTTPServer((host, port), HybridRAGRequestHandler)
    print(f"⚡ Hybrid RAG REST Endpoint running at: http://{host}:{port}/")
    print(f"   - Diagnostic Endpoint: http://{host}:{port}/health")
    print(f"   - Query Endpoint:      POST http://{host}:{port}/query")
    print(f"   - Eval Endpoint:       http://{host}:{port}/eval")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Hybrid RAG server...")
        server.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hybrid RAG REST Endpoint Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    args = parser.parse_args()
    start_server(host=args.host, port=args.port)
