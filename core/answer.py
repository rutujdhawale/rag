"""
core/answer.py

Prompt construction, citation parsing/validation/repair and no-answer handling.

Sources are numbered [1]..[n] in the prompt; each number maps to exactly one
chunk id (document + page + ordinal). After generation, citations are
normalised, invalid numbers are removed, weak citations are pruned, strong
uncited claims get the source they match, and the cited chunks are returned
so the TUI can show and expand them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.retrieval import ScoredChunk
from core.textutil import keyword_overlap, tokenize, truncate_to_tokens

NOT_FOUND_MARKER = "NOT_FOUND"

SYSTEM_PROMPT = """You are a careful research assistant that answers questions using ONLY the numbered sources provided.

Rules:
1. Every factual sentence must end with citations like [1] or [2][3] pointing to the sources that support it. Cite only the sources that directly state that fact, not every source you read.
   - In a bullet list, put the citation at the end of each bullet, on the same line.
   - In a table, put the citation inside the last cell of each row.
   - Never collect all citations on a separate line or at the end of the answer.
2. Use only information in the sources. Do not use outside knowledge, even if you know the answer.
3. If the sources do not contain the answer, reply with a first line of exactly "NOT_FOUND" and then one sentence explaining what is missing. Do not guess.
4. If the sources only partly answer the question, answer the supported part with citations and say clearly what is not covered.
5. If sources disagree, say so and cite each side.
6. The conversation context and summaries are NOT sources. Use them only to understand what the user is referring to; never cite them.
7. Be concise and well structured. Use Markdown (bullets, short tables, code blocks) when it helps."""


@dataclass
class Citation:
    number: int
    chunk_id: str
    source: str
    page: Optional[int]
    text: str
    score: Optional[float] = None


@dataclass
class ParsedAnswer:
    text: str
    not_found: bool
    citations: List[Citation] = field(default_factory=list)  # cited, in order of first use
    invalid_citations: List[int] = field(default_factory=list)
    uncited_sentences: int = 0
    auto_cited: int = 0         # citations added by repair_citations
    pruned_citations: int = 0   # weak citations removed by repair_citations


def format_sources(chunks: List[ScoredChunk], max_tokens_per_chunk: int = 700) -> str:
    blocks = []
    for n, sc in enumerate(chunks, 1):
        c = sc.chunk
        loc = f"{c.source}" + (f", page {c.page}" if c.page else "")
        blocks.append(f"[{n}] ({loc})\n{truncate_to_tokens(c.text, max_tokens_per_chunk)}")
    return "\n\n".join(blocks)


WEB_TOOL_RULE = """
8. Some numbered sources may be web pages (their source is a URL); they already passed source and relevance checks, cite them like the others. You can also call the web_search tool, but only when the sources do not answer the question or it needs current information (news, prices, latest versions, recent events). Do not call it when the sources already answer. Reply NOT_FOUND only if neither the sources nor the web results answer."""


def build_messages(question: str, chunks: List[ScoredChunk], memory_context: str = "",
                   standalone_question: Optional[str] = None, web_tool: bool = False) -> List[dict]:
    parts = []
    if memory_context:
        parts.append("## Conversation context (not a source, do not cite)\n" + memory_context)
    parts.append("## Sources\n" + (format_sources(chunks) if chunks else "(no sources found)"))
    q = question
    if standalone_question and standalone_question.strip().lower() != question.strip().lower():
        q = f"{question}\n(Interpreted as: {standalone_question})"
    parts.append("## Question\n" + q)
    system = SYSTEM_PROMPT + (WEB_TOOL_RULE if web_tool else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)}]


_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_CITE_ONLY_LINE = re.compile(r"^\s*(?:\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")
# Sentence boundary: end punctuation or a closing citation, whitespace, then a new sentence.
_SPLIT_RE = re.compile(r"(?<=[.!?\]])(\s+)(?=[A-Z\"'(*])")
_MD_RE = re.compile(r"[*_`|>#]+|(?<!\w)-+(?!\w)")

# Citation repair thresholds: share of a claim's content words found in a source.
AUTO_CITE_MIN = 0.4    # an uncited claim gets a citation only at or above this
PRUNE_FLOOR = 0.2      # a cited source below this ...
PRUNE_RATIO = 0.5      # ... and below half the best cited source is dropped from that claim
MIN_CLAIM_TOKENS = 4   # shorter claims are left alone

# Some models (e.g. gpt-oss) cite as 【1】, 【1†L3-L5】 or ［1］; fold them to [1].
_ALT_CITE_RE = re.compile("[【［]\\s*(\\d+(?:\\s*[,;]\\s*\\d+)*)[^】］\\n]{0,40}[】］]")


def normalize_citations(text: str) -> str:
    return _ALT_CITE_RE.sub(lambda m: f"[{m.group(1)}]", text)


def _nums(s: str) -> List[int]:
    return [int(x) for m in _CITE_RE.finditer(s) for x in re.split(r"\s*[,;]\s*", m.group(1))]


def _plain(claim: str) -> str:
    return _MD_RE.sub(" ", _CITE_RE.sub("", claim))


def _attach_orphan_citations(text: str) -> str:
    """Join a line that holds only citations onto the line directly above it."""
    out: List[str] = []
    for line in text.split("\n"):
        prev = out[-1] if out else ""
        if _CITE_ONLY_LINE.match(line) and prev.strip() and not prev.lstrip().startswith("```"):
            p = prev.rstrip()
            if p.endswith("|"):  # table row: inside the last cell
                out[-1] = p[:-1].rstrip() + " " + line.strip() + " |"
            else:
                out[-1] = p + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


def _claim_lines(lines: List[str]):
    """Yield (index, kind) for lines carrying claims: 'row' for table body rows, 'text' otherwise."""
    in_code = False
    for i, line in enumerate(lines):
        st = line.strip()
        if st.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not st or st.startswith("#") or _TABLE_SEP.match(st):
            continue
        if st.startswith("|"):
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not _TABLE_SEP.match(nxt):  # skip the header row
                yield i, "row"
        else:
            yield i, "text"


def iter_claims(text: str) -> List[str]:
    """Claims = sentences of prose and bullet lines, plus table body rows (citations kept)."""
    lines = text.split("\n")
    claims: List[str] = []
    for i, kind in _claim_lines(lines):
        if kind == "row":
            claims.append(lines[i])
        else:
            claims.extend(p for p in _SPLIT_RE.split(lines[i])[::2] if p.strip())
    return claims


def _repair_claim(claim: str, chunks: List[ScoredChunk], row: bool, stats: Dict[str, int]) -> str:
    clean = _plain(claim)
    if len(tokenize(clean)) < MIN_CLAIM_TOKENS:
        return claim
    cited = list(dict.fromkeys(n for n in _nums(claim) if 1 <= n <= len(chunks)))
    if cited:
        if len(cited) < 2:
            return claim
        score = {n: keyword_overlap(clean, chunks[n - 1].chunk.text) for n in cited}
        best = max(score.values())
        drop = {n for n in cited if score[n] < PRUNE_FLOOR and score[n] < best * PRUNE_RATIO}
        if not drop:
            return claim
        stats["pruned"] += len(drop)

        def _fix(m: re.Match) -> str:
            keep = [x for x in re.split(r"\s*[,;]\s*", m.group(1)) if int(x) not in drop]
            return f"[{', '.join(keep)}]" if keep else ""

        return _CITE_RE.sub(_fix, claim)
    # Uncited: attach the single best-matching source when the match is strong.
    score = {n: keyword_overlap(clean, sc.chunk.text) for n, sc in enumerate(chunks, 1)}
    n = max(score, key=score.get)
    if score[n] < AUTO_CITE_MIN:
        return claim
    stats["added"] += 1
    body = claim.rstrip()
    tail = claim[len(body):]
    if row and body.endswith("|"):
        return body[:-1].rstrip() + f" [{n}] |" + tail
    return body + f" [{n}]" + tail


def repair_citations(text: str, chunks: List[ScoredChunk]) -> Tuple[str, Dict[str, int]]:
    """Deterministic clean-up of the model's citations.

    1. A line holding only citations is joined to the line above it.
    2. A claim citing several sources drops those sharing almost none of its words.
    3. An uncited claim gets the one source holding at least 40% of its content words.
    """
    stats = {"pruned": 0, "added": 0}
    if not chunks:
        return text, stats
    lines = _attach_orphan_citations(text).split("\n")
    for i, kind in list(_claim_lines(lines)):
        if kind == "row":
            lines[i] = _repair_claim(lines[i], chunks, True, stats)
            continue
        parts = _SPLIT_RE.split(lines[i])
        for j in range(0, len(parts), 2):
            if parts[j].strip():
                parts[j] = _repair_claim(parts[j], chunks, False, stats)
        lines[i] = "".join(parts)
    return "\n".join(lines), stats


def parse_answer(text: str, chunks: List[ScoredChunk], repair: bool = True) -> ParsedAnswer:
    raw = normalize_citations(text.strip())
    not_found = raw.upper().startswith(NOT_FOUND_MARKER)
    body = raw[len(NOT_FOUND_MARKER):].lstrip(" :\n-") if not_found else raw
    if not_found and not body:
        body = "The indexed documents do not contain information to answer this question."

    invalid: List[int] = []
    for n in _nums(body):
        if not 1 <= n <= len(chunks) and n not in invalid:
            invalid.append(n)
    # Remove citations that point at nothing so the reader never sees a broken reference.
    if invalid:
        def _fix(m: re.Match) -> str:
            keep = [x for x in re.split(r"\s*[,;]\s*", m.group(1)) if 1 <= int(x) <= len(chunks)]
            return f"[{', '.join(keep)}]" if keep else ""

        body = _CITE_RE.sub(_fix, body)

    rstats = {"pruned": 0, "added": 0}
    if repair and not not_found:
        body, rstats = repair_citations(body, chunks)

    order: List[int] = []
    for n in _nums(body):
        if 1 <= n <= len(chunks) and n not in order:
            order.append(n)
    citations = [
        Citation(n, chunks[n - 1].chunk.id, chunks[n - 1].chunk.source, chunks[n - 1].chunk.page,
                 chunks[n - 1].chunk.text, chunks[n - 1].rerank_score)
        for n in order
    ]
    uncited = 0
    if not not_found:
        for claim in iter_claims(body):
            if len(_plain(claim).strip()) > 40 and not _CITE_RE.search(claim):
                uncited += 1
    return ParsedAnswer(body, not_found, citations, invalid, uncited, rstats["added"], rstats["pruned"])


def citation_support(parsed: ParsedAnswer) -> float:
    """Share of each cited claim's content words found in the chunks it cites, averaged (0..1).

    A cheap, deterministic faithfulness proxy used in evaluation and shown
    in the TUI; it is not a substitute for reading the source.
    """
    by_num: Dict[int, str] = {c.number: c.text for c in parsed.citations}
    scores = []
    for claim in iter_claims(parsed.text):
        nums = [n for n in _nums(claim) if n in by_num]
        clean = _plain(claim)
        if not nums or not tokenize(clean):
            continue
        scores.append(max(keyword_overlap(clean, by_num[n]) for n in nums))
    return sum(scores) / len(scores) if scores else 0.0


def not_found_message(reason: str = "") -> str:
    base = "I couldn't find this in the indexed documents."
    return f"{base} {reason}".strip()
