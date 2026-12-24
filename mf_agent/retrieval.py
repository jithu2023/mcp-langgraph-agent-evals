"""Help-article retrieval: keyword (TF-IDF), dense (embeddings) and a hybrid of the two.

Keyword search is good at exact terms ("e-NACH", "LTCG", a scheme name) and bad at rewording:
"Is there a charge for selling early?" shares no useful words with the exit load article.
Embeddings handle rewording but can blur exact terms. The hybrid ranks articles with both and
merges the two rankings with reciprocal rank fusion, so each method covers the other's gaps.

The retriever can also decline to answer. If neither method finds a close enough article, it
returns nothing and the agent says it doesn't know, instead of citing the least bad match.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

Mode = Literal["keyword", "dense", "hybrid"]

# bge models are trained to see this prefix on short search queries (not on the documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_SUFFIXES = ("ing", "ed", "es", "s")
_STOP = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "in", "on", "for", "and", "or", "it",
    "my", "i", "me", "do", "did", "does", "what", "why", "how", "when", "can", "this", "that",
    "your", "you", "with", "from", "at", "by", "as", "if", "now", "happen",
}


def tokens(text: str) -> list[str]:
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


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Small local embedding model (ONNX, CPU). Downloaded once on first use, then cached."""

    def __init__(self, model: str | None = None) -> None:
        from fastembed import TextEmbedding  # optional dependency: pip install ".[dense]"

        self._model = TextEmbedding(model or os.environ.get("MF_AGENT_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.embed([QUERY_PREFIX + text]))), dtype=np.float32)


def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


@dataclass
class Retriever:
    articles: list[dict[str, str]]
    mode: Mode = "keyword"
    embedder: Embedder | None = None
    keyword_min: float = 0.05  # TF-IDF cosine below this counts as no keyword match
    dense_min: float = 0.0  # embedding cosine below this counts as no semantic match
    fusion: Literal["convex", "convex_mm", "rrf"] = "convex"
    alpha: float = 0.7  # convex fusion: weight on the embedding score, the rest on keywords
    rrf_k: int = 60
    _vectorizer: TfidfVectorizer = field(init=False, repr=False)
    _kw_matrix: Any = field(init=False, repr=False)
    _dense_matrix: np.ndarray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        docs = [f"{a['title']} {a['text']}" for a in self.articles]
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True
        )
        self._kw_matrix = self._vectorizer.fit_transform(docs)
        if self.mode != "keyword":
            if self.embedder is None:
                raise ValueError(f"mode {self.mode!r} needs an embedder")
            self._dense_matrix = _unit(self.embedder.embed_documents(docs))

    def scores(self, query: str) -> tuple[np.ndarray, np.ndarray | None]:
        kw = cosine_similarity(self._vectorizer.transform([query]), self._kw_matrix)[0]
        if self._dense_matrix is None or self.embedder is None:
            return kw, None
        q = _unit(self.embedder.embed_query(query))
        return kw, self._dense_matrix @ q

    def search(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        kw, dense = self.scores(query)
        n = len(self.articles)
        if self.mode == "keyword" or dense is None:
            order = [int(i) for i in np.argsort(-kw, kind="stable")]
            keep = [i for i in order if kw[i] >= self.keyword_min]
        elif self.mode == "dense":
            order = [int(i) for i in np.argsort(-dense, kind="stable")]
            keep = [i for i in order if dense[i] >= self.dense_min]
        else:
            # An article only earns keyword credit if it actually matched some words.
            kw_hit = np.where(kw >= self.keyword_min, kw, 0.0)
            if self.fusion == "rrf":
                # Rank-only fusion: ignores how confident each method is.
                kw_rank = {int(i): r for r, i in enumerate(np.argsort(-kw_hit, kind="stable"))}
                dense_rank = {int(i): r for r, i in enumerate(np.argsort(-dense, kind="stable"))}
                fused = [
                    1 / (self.rrf_k + dense_rank[i]) + (1 / (self.rrf_k + kw_rank[i]) if kw_hit[i] else 0.0)
                    for i in range(n)
                ]
            elif self.fusion == "convex_mm":
                # Score fusion with both score lists min-max scaled per query, so each method's
                # spread of scores (not its raw scale) decides how much it moves the ranking.
                fused = list(self.alpha * _minmax(dense) + (1 - self.alpha) * _minmax(kw_hit))
            else:
                # Score fusion on raw cosines: keyword cosines are small (0.1 to 0.4), so a single
                # shared word cannot outvote a confident embedding match.
                fused = list(self.alpha * dense + (1 - self.alpha) * kw_hit)
            order = sorted(range(n), key=lambda i: (-fused[i], -dense[i]))
            # Decline when neither method found a close enough article.
            keep = [i for i in order if dense[i] >= self.dense_min or kw[i] >= self.keyword_min]
        out = []
        for i in keep[:k]:
            item: dict[str, Any] = {
                "id": self.articles[i]["id"],
                "title": self.articles[i]["title"],
                "text": self.articles[i]["text"],
                "score": round(float(kw[i] if dense is None or self.mode == "keyword" else dense[i]), 4),
                "keyword_score": round(float(kw[i]), 4),
            }
            if dense is not None:
                item["dense_score"] = round(float(dense[i]), 4)
            out.append(item)
        return out


def load_articles() -> list[dict[str, str]]:
    articles: list[dict[str, str]] = json.loads((DATA_DIR / "faq.json").read_text())
    return articles


def configured_mode() -> Mode:
    mode = os.environ.get("MF_AGENT_RETRIEVAL", "keyword").lower()
    if mode not in ("keyword", "dense", "hybrid"):
        raise ValueError(f"MF_AGENT_RETRIEVAL must be keyword, dense or hybrid, not {mode!r}")
    return mode  # type: ignore[return-value]


# Hybrid settings were chosen by `python -m evals.tune` on evals/dev.jsonl, never on the golden
# test set. Keyword-only mode keeps its original threshold so it stays a fair baseline.
DEFAULTS: dict[str, Any] = {"fusion": "convex", "alpha": 0.8, "keyword_min": 0.15, "dense_min": 0.64}
KEYWORD_ONLY_MIN = 0.05


@lru_cache(maxsize=4)
def get_retriever(mode: Mode | None = None) -> Retriever:
    mode = mode or configured_mode()
    embedder = None if mode == "keyword" else FastEmbedEmbedder()
    return Retriever(
        load_articles(),
        mode=mode,
        embedder=embedder,
        fusion=os.environ.get("MF_AGENT_FUSION", DEFAULTS["fusion"]),  # type: ignore[arg-type]
        alpha=float(os.environ.get("MF_AGENT_ALPHA", DEFAULTS["alpha"])),
        keyword_min=float(
            os.environ.get("MF_AGENT_KEYWORD_MIN", KEYWORD_ONLY_MIN if mode == "keyword" else DEFAULTS["keyword_min"])
        ),
        dense_min=float(os.environ.get("MF_AGENT_DENSE_MIN", DEFAULTS["dense_min"])),
    )
