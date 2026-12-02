"""
core/textutil.py

Small, dependency-light text helpers used across retrieval and memory:
BM25 tokenization, token counting, hashing and near-duplicate detection.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Iterable, List, Set

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-+#][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its of on or
    that the their them then there these they this to was were what when where which who
    why will with you your do does did can could should would about than so not no yes
    explain describe tell me give list please""".split()
)


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """Lowercase, split on non-alphanumerics (keeps tokens like `ipv4`, `802.11`, `c++`)."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline or not installed
        return None


def count_tokens(text: str) -> int:
    """Token count with tiktoken (cl100k), falling back to a chars/4 estimate."""
    if not text:
        return 0
    enc = _encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    enc = _encoder()
    if enc is None:
        return text[: max_tokens * 4]
    ids = enc.encode(text, disallowed_special=())
    return text if len(ids) <= max_tokens else enc.decode(ids[:max_tokens])


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def shingles(text: str, n: int = 5) -> Set[int]:
    """Word n-gram shingles (hashed) for near-duplicate detection."""
    words = tokenize(text, drop_stopwords=False)
    if len(words) < n:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


def jaccard(a: Set[int], b: Set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def keyword_overlap(query: str, text: str) -> float:
    """Fraction of query content tokens present in text."""
    q = set(tokenize(query))
    if not q:
        return 0.0
    t = set(tokenize(text))
    return len(q & t) / len(q)


def unique(seq: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
