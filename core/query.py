"""
core/query.py

Query understanding: decide cheaply (heuristics) whether a query needs an
LLM rewrite, then build the search plan:

* follow-up resolution ("what about its disadvantages?") using recent turns,
* decomposition of comparisons / multi-part questions into sub-queries,
* expansion of acronyms mined from the corpus itself ("UDP" ->
  "User Datagram Protocol"), used as an extra multi-query variant.

The LLM is only called when the heuristics say a rewrite is needed, so most
standalone questions cost zero extra API calls.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from core.textutil import tokenize, unique

logger = logging.getLogger(__name__)

_FOLLOWUP_PRONOUNS = {"it", "its", "they", "them", "their", "this", "that", "these", "those",
                      "he", "she", "his", "her", "one", "ones", "former", "latter"}
_FOLLOWUP_STARTS = ("and ", "also ", "what about", "how about", "why ", "why?", "how so",
                    "more ", "tell me more", "elaborate", "explain more", "and?", "same for",
                    "what else", "can you expand", "give an example", "example")
_COMPARE_RE = re.compile(
    r"(?:difference|differences|compare|comparison|contrast)\s+(?:between\s+)?(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)[?.!]*$",
    re.I)
_VS_RE = re.compile(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+?)[?.!]*$", re.I)
_ACRO_AFTER = re.compile(r"\b([A-Z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,5})\s*\(\s*([A-Z][A-Z0-9]{1,7}s?)\s*\)")
_ACRO_BEFORE = re.compile(r"\b([A-Z][A-Z0-9]{1,7})\s*\(\s*([A-Z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,5})\s*\)")


@dataclass
class QueryPlan:
    original: str
    standalone: str
    search_queries: List[str]
    rewritten: bool = False
    rewrite_reason: str = ""
    decomposed: bool = False
    expansions: Dict[str, str] = field(default_factory=dict)
    llm_calls: int = 0


def build_acronym_map(texts: Iterable[str]) -> Dict[str, str]:
    """Mine 'Long Form (ABBR)' and 'ABBR (Long Form)' pairs from the corpus."""
    found: Dict[str, Dict[str, int]] = {}
    for text in texts:
        for long, abbr in _ACRO_AFTER.findall(text):
            words = long.split()
            # keep only the trailing words whose initials can spell the acronym
            letters = abbr.rstrip("s").upper()
            cand = words[-len(letters):] if len(words) >= len(letters) else words
            if "".join(w[0].upper() for w in cand) == letters or len(letters) <= 2:
                found.setdefault(letters, {}).setdefault(" ".join(cand), 0)
                found[letters][" ".join(cand)] += 1
        for abbr, long in _ACRO_BEFORE.findall(text):
            letters = abbr.upper()
            if long.split() and long.split()[0][0].upper() == letters[0]:
                found.setdefault(letters, {}).setdefault(long, 0)
                found[letters][long] += 1
    return {a: " ".join(max(forms, key=forms.get).split()) for a, forms in found.items() if len(a) >= 2}


def needs_followup_resolution(question: str, has_history: bool) -> bool:
    if not has_history:
        return False
    q = question.strip().lower()
    words = re.findall(r"[a-z']+", q)
    if not words:
        return False
    if q.startswith(_FOLLOWUP_STARTS):
        return True
    if any(w in _FOLLOWUP_PRONOUNS for w in words):
        return True
    return len(tokenize(q)) <= 2  # e.g. "advantages?" or "and the cons?"


def decompose_heuristic(question: str) -> List[str]:
    q = question.strip()
    m = _COMPARE_RE.search(q) or _VS_RE.match(q)
    if m:
        a, b = m.group(1).strip(" ,"), m.group(2).strip(" ,")
        if a and b and len(a) < 80 and len(b) < 80:
            return [a, b]
    parts = [p.strip() for p in re.split(r"\?\s+", q) if p.strip()]
    if len(parts) > 1:
        return [p if p.endswith("?") else p + "?" for p in parts][:4]
    return []


def expand_terms(question: str, acronyms: Dict[str, str]) -> Dict[str, str]:
    out = {}
    for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]{1,7}\b", question):
        key = tok.upper()
        if key in acronyms and (tok.isupper() or tok.lower() == key.lower()):
            if acronyms[key].lower() not in question.lower():
                out[key] = acronyms[key]
    return out


REWRITE_PROMPT = """Rewrite the user's latest message into one standalone search question for a document search engine.
Resolve pronouns and references using the conversation. Keep technical terms exact. Do not answer it.
Return only the rewritten question.

Conversation:
{history}

Latest message: {question}
Standalone question:"""

SEARCH_REWRITE_PROMPT = """The search below found weak matches. Rewrite the question using different, more specific keywords
(synonyms, expanded acronyms, likely technical terms) that would appear in a textbook or notes on the topic.
Return only the rewritten search query.

Question: {question}
Rewritten query:"""


class QueryAnalyzer:
    def __init__(self, llm=None, acronyms: Optional[Dict[str, str]] = None):
        self.llm = llm
        self.acronyms = acronyms or {}

    def plan(self, question: str, recent_turns: List[dict], cancel=None) -> QueryPlan:
        question = question.strip()
        plan = QueryPlan(original=question, standalone=question, search_queries=[question])
        if needs_followup_resolution(question, bool(recent_turns)):
            plan.standalone = self._resolve_followup(question, recent_turns, plan, cancel)
            plan.rewritten = plan.standalone.lower() != question.lower()
            plan.rewrite_reason = "follow-up resolved from conversation"
        subs = decompose_heuristic(plan.standalone)
        if subs:
            plan.decomposed = True
        plan.expansions = expand_terms(plan.standalone, self.acronyms)
        queries = [plan.standalone, *subs]
        if plan.expansions:
            expanded = plan.standalone
            for abbr, long in plan.expansions.items():
                expanded = re.sub(rf"\b{re.escape(abbr)}\b", f"{abbr} ({long})", expanded, flags=re.I)
            queries.append(expanded)
        plan.search_queries = unique(q for q in queries if q.strip())
        return plan

    def _resolve_followup(self, question: str, turns: List[dict], plan: QueryPlan, cancel) -> str:
        history = "\n".join(f"{t['role']}: {t['content'][:400]}" for t in turns[-4:])
        if self.llm is not None:
            try:
                res = self.llm.complete("rewrite", [{"role": "user", "content": REWRITE_PROMPT.format(
                    history=history, question=question)}], cancel=cancel)
                plan.llm_calls += 1
                text = res.text.strip().strip('"').splitlines()[0].strip()
                if 3 <= len(text) <= 300:
                    return text
            except Exception as exc:
                if type(exc).__name__ == "LLMCancelled":
                    raise
                logger.warning("follow-up rewrite failed, using heuristic: %s", exc)
        # Heuristic fallback: attach key terms from the last user question.
        last_user = next((t["content"] for t in reversed(turns) if t["role"] == "user"), "")
        terms = [t for t in tokenize(last_user) if t not in tokenize(question)][:6]
        return f"{question} ({' '.join(terms)})" if terms else question

    def rewrite_for_search(self, question: str, cancel=None) -> Optional[str]:
        """Corrective rewrite when retrieval evidence is weak. Returns None if unavailable."""
        if self.llm is None:
            return None
        try:
            res = self.llm.complete("rewrite", [{"role": "user", "content": SEARCH_REWRITE_PROMPT.format(
                question=question)}], cancel=cancel)
            text = res.text.strip().strip('"').splitlines()[0].strip()
            return text if 3 <= len(text) <= 300 and text.lower() != question.lower() else None
        except Exception as exc:
            if type(exc).__name__ == "LLMCancelled":
                raise
            logger.warning("search rewrite failed: %s", exc)
            return None
