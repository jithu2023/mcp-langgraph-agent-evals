"""Tool implementations used by the MCP server.

These are plain, typed functions with no MCP or LangGraph dependency, so they can be
unit-tested directly. The MCP server in ``mcp_server.py`` is a thin wrapper around them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class ToolError(ValueError):
    """Raised for bad tool input. The MCP server reports it to the client as a tool error."""


@lru_cache(maxsize=1)
def _investors() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads((DATA_DIR / "investors.json").read_text())
    return data


def _get_investor(investor_id: str) -> dict[str, Any]:
    investor = _investors().get(investor_id.strip().upper())
    if investor is None:
        raise ToolError(f"Unknown investor_id: {investor_id!r}")
    return investor


def get_portfolio(investor_id: str) -> dict[str, Any]:
    """Current holdings with value per fund and the total, in rupees."""
    inv = _get_investor(investor_id)
    holdings = [
        {**h, "value": round(h["units"] * h["nav"], 2)} for h in inv["holdings"]
    ]
    return {
        "investor_id": investor_id.upper(),
        "name": inv["name"],
        "holdings": holdings,
        "total_value": round(sum(h["value"] for h in holdings), 2),
    }


def get_sip_status(investor_id: str) -> dict[str, Any]:
    """All SIPs with status, last debit result and missed instalments in the last 6 months."""
    inv = _get_investor(investor_id)
    return {"investor_id": investor_id.upper(), "sips": inv["sips"]}


def get_kyc_status(investor_id: str) -> dict[str, Any]:
    """KYC status (verified, pending_rekyc or on_hold) and the reason when it is not verified."""
    inv = _get_investor(investor_id)
    return {
        "investor_id": investor_id.upper(),
        "kyc_status": inv["kyc_status"],
        "note": inv["kyc_note"],
    }


_SUFFIXES = ("ing", "ed", "es", "s")
_STOP = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "in", "on", "for", "and", "or", "it",
    "my", "i", "me", "do", "did", "does", "what", "why", "how", "when", "can", "this", "that",
    "your", "you", "with", "from", "at", "by", "as", "if", "now", "happen",
}


def _tokens(text: str) -> list[str]:
    """Lowercase word tokens with a light suffix strip, so "missed"/"miss" and "fails"/"fail" match."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        for suf in _SUFFIXES:
            if len(w) > len(suf) + 2 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        if w not in _STOP:
            out.append(w)
    return out


@dataclass(frozen=True)
class _FaqIndex:
    ids: list[str]
    titles: list[str]
    texts: list[str]
    vectorizer: TfidfVectorizer
    matrix: Any


@lru_cache(maxsize=1)
def _faq_index() -> _FaqIndex:
    faq: list[dict[str, str]] = json.loads((DATA_DIR / "faq.json").read_text())
    docs = [f"{f['title']} {f['text']}" for f in faq]
    vectorizer = TfidfVectorizer(
        tokenizer=_tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(docs)
    return _FaqIndex(
        ids=[f["id"] for f in faq],
        titles=[f["title"] for f in faq],
        texts=[f["text"] for f in faq],
        vectorizer=vectorizer,
        matrix=matrix,
    )


def search_faq(query: str, k: int = 2, min_score: float = 0.05) -> list[dict[str, Any]]:
    """Retrieve the top-k help articles for a question (TF-IDF cosine similarity)."""
    if not query.strip():
        raise ToolError("query must not be empty")
    if not 1 <= k <= 5:
        raise ToolError("k must be between 1 and 5")
    idx = _faq_index()
    scores = cosine_similarity(idx.vectorizer.transform([query]), idx.matrix)[0]
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {"id": idx.ids[i], "title": idx.titles[i], "text": idx.texts[i], "score": round(float(scores[i]), 4)}
        for i in ranked
        if scores[i] >= min_score
    ]
