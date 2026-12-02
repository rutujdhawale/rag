"""
core/logging_setup.py

Structured (JSON lines) logging for the application.

The TUI owns the terminal, so logs go to `logs/hybrid_rag.log` instead of
stderr. Call `configure_logging()` once at startup; modules just use
`logging.getLogger(__name__)`.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import time
from pathlib import Path
from typing import Optional

_SECRET_HINTS = ("api_key", "apikey", "authorization", "token", "secret", "password")


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line, scrubbing secret-looking fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if isinstance(extra, dict):
            payload["data"] = {
                k: ("***" if any(h in k.lower() for h in _SECRET_HINTS) else v)
                for k, v in extra.items()
            }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


_configured = False


def configure_logging(log_dir: Path | str = "./logs", level: int = logging.INFO,
                      to_stderr: bool = False) -> Optional[Path]:
    """Install a rotating JSON log file handler on the root logger (idempotent)."""
    global _configured
    root = logging.getLogger()
    if _configured:
        return None
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "hybrid_rag.log"
    # Remove handlers installed by legacy basicConfig calls so nothing writes into the TUI.
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3,
                                                   encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    if to_stderr:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(sh)
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "faiss", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
    return path


def log_event(logger: logging.Logger, msg: str, **data) -> None:
    """Log an INFO event with structured data."""
    logger.info(msg, extra={"data": data})
