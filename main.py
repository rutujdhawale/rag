"""
main.py

Primary terminal entrypoint for the Hybrid RAG system.
Features:
  - Senior-Product-Designer quality TUI with real-time streaming, command palette,
    hybrid retrieval telemetry, and source citations.
  - Sub-second instant startup via pre-built FAISS index & chunk cache.
  - CLI arguments support:
      python main.py                  # Launches interactive TUI
      python main.py --query "..."    # Single-shot fast query in terminal
      python main.py --telemetry      # Launch TUI with retrieval telemetry enabled
      python main.py --rebuild        # Force rebuild of FAISS & chunk cache
"""

import os
import sys

# Windows PyTorch C-extension safeguards and HuggingFace offline defaults
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None
    if "torchaudio" not in sys.modules:
        sys.modules["torchaudio"] = None

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
from ui.tui import run_tui


def main():
    parser = argparse.ArgumentParser(
        description="⚡ Hybrid RAG — Dense + Sparse AI Retrieval Engine (TUI & CLI)"
    )
    parser.add_argument(
        "-q", "--query",
        type=str,
        default=None,
        help="Run a single question non-interactively and print the answer."
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Enable detailed Reciprocal Rank Fusion (RRF) candidate telemetry."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-parsing documents in ./data and rebuild FAISS index."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run comprehensive system and API endpoint diagnostic health check."
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the lightweight REST API server endpoint."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the REST API server (default: 8000)."
    )
    parser.add_argument(
        "-s", "--session",
        type=str,
        default=None,
        help="Load and resume a past conversation session by ID or prefix."
    )

    args = parser.parse_args()

    if args.serve:
        from pipeline.api_endpoint import start_server
        start_server(port=args.port)
        return

    if args.check:
        from pipeline.diagnostic import run_system_diagnostics, render_diagnostics_table
        from ui.tui import load_tui_pipeline
        print("Running Hybrid RAG system and endpoint diagnostics...")
        vs, bm25, chunks = None, None, None
        try:
            vs, bm25, chunks = load_tui_pipeline(force_rebuild=False)
        except Exception:
            pass
        diags = run_system_diagnostics(vectorstore=vs, bm25=bm25, chunks=chunks)
        render_diagnostics_table(diags)
        return

    try:
        run_tui(
            force_rebuild=args.rebuild,
            telemetry_default=args.telemetry,
            single_query=args.query,
            session_id=args.session,
        )
    except KeyboardInterrupt:
        print("\nSession interrupted. Exiting.")
        sys.exit(0)


if __name__ == "__main__":
    main()