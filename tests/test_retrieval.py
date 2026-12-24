"""Hybrid retrieval logic, tested with a tiny fake embedder so no model download is needed."""

import numpy as np

from mf_agent.retrieval import Retriever

ARTICLES = [
    {"id": "exit-load", "title": "What is an exit load?", "text": "A fee when units are redeemed early."},
    {"id": "sip-missed", "title": "Why did my SIP fail?", "text": "Your bank may charge a return fee."},
    {"id": "statement", "title": "Account statement", "text": "Download a statement from the app."},
]

# Each "concept" is one dimension; words map onto concepts the way an embedding model would.
CONCEPTS = {
    "fee": 0, "charge": 0, "penalty": 0, "load": 0,
    "early": 1, "redeemed": 1, "selling": 1, "exit": 1,
    "sip": 2, "fail": 2, "bank": 2, "return": 2,
    "statement": 3, "download": 3,
}


class FakeEmbedder:
    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(len(set(CONCEPTS.values())) + 1, dtype=np.float32)
        for w in text.lower().replace("?", " ").replace(".", " ").split():
            if w in CONCEPTS:
                v[CONCEPTS[w]] += 1
        if not v.any():
            v[-1] = 1  # unrelated text points somewhere no article lives
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def make(mode: str, dense_min: float = 0.5) -> Retriever:
    return Retriever(ARTICLES, mode=mode, embedder=FakeEmbedder(), dense_min=dense_min)  # type: ignore[arg-type]


def test_keyword_is_fooled_by_a_shared_word() -> None:
    # "charge" appears in the SIP article, so keyword search picks it for an exit load question.
    assert make("keyword").search("Is there a charge for selling my fund?", k=1)[0]["id"] == "sip-missed"


def test_hybrid_recovers_the_reworded_question() -> None:
    top = make("hybrid").search("Is there a charge for selling my fund?", k=1)
    assert top[0]["id"] == "exit-load"
    assert {"keyword_score", "dense_score"} <= set(top[0])


def test_hybrid_declines_when_nothing_is_close() -> None:
    assert make("hybrid").search("book me a flight to Delhi", k=2) == []


def test_exact_keyword_match_still_counts_when_embeddings_are_unsure() -> None:
    # A very high dense threshold disables the semantic side; an exact keyword hit still answers.
    assert make("hybrid", dense_min=1.1).search("download statement", k=1)[0]["id"] == "statement"


def test_dense_and_hybrid_modes_need_an_embedder() -> None:
    import pytest

    with pytest.raises(ValueError, match="needs an embedder"):
        Retriever(ARTICLES, mode="hybrid")


def test_rank_only_fusion_lets_one_shared_word_win() -> None:
    # Why the default is score fusion: with ranks alone, the keyword hit on "charge" outvotes a
    # much more confident embedding match.
    r = Retriever(ARTICLES, mode="hybrid", embedder=FakeEmbedder(), dense_min=0.5, fusion="rrf")  # type: ignore[arg-type]
    assert r.search("Is there a charge for selling my fund?", k=1)[0]["id"] == "sip-missed"
