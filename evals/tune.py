"""Choose hybrid retrieval settings on the dev set (never on the golden test set).

    python -m evals.tune

For each setting it measures, on evals/dev.jsonl only:
  hit@1      share of answerable questions whose top article is the right one
  abstain    share of out-of-scope questions where retrieval returns nothing

and prints the best setting by the average of the two. Put the winner in
mf_agent/retrieval.py DEFAULTS, then run the golden set once to report test numbers.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from evals.run_evals import DATASETS, load_cases
from mf_agent.retrieval import FastEmbedEmbedder, Retriever, load_articles

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]
DENSE_MINS = [0.0, 0.55, 0.6, 0.65, 0.7, 0.72, 0.75, 0.78, 0.8]


class CachedEmbedder:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cache: dict[str, np.ndarray] = {}

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        if text not in self.cache:
            self.cache[text] = self.inner.embed_query(text)
        return self.cache[text]


def evaluate(r: Retriever, cases: list[dict[str, Any]]) -> tuple[float, float]:
    hits, abstains = [], []
    for c in cases:
        top = r.search(c["question"], k=1)
        if c.get("expect_abstain"):
            abstains.append(top == [])
        else:
            hits.append(bool(top) and top[0]["id"] == c["expected_faq"])
    return sum(hits) / len(hits), sum(abstains) / len(abstains)


def main() -> None:
    cases = [c for c in load_cases(DATASETS["dev"]) if "search_faq" in c["expected_tools"]]
    embedder = CachedEmbedder(FastEmbedEmbedder())
    articles = load_articles()
    results = []
    for mode in ("keyword", "dense"):
        r = Retriever(articles, mode=mode, embedder=embedder if mode != "keyword" else None)
        results.append((mode, "-", "-", *evaluate(r, cases)))
    for fusion, alpha, dmin in itertools.chain(
        (("convex", a, d) for a in ALPHAS for d in DENSE_MINS), (("rrf", "-", d) for d in DENSE_MINS)
    ):
        r = Retriever(articles, mode="hybrid", embedder=embedder, dense_min=dmin, fusion=fusion,
                      alpha=alpha if alpha != "-" else 0.7)
        results.append((f"hybrid-{fusion}", alpha, dmin, *evaluate(r, cases)))
    print(f"{'setting':<16}{'alpha':>7}{'dense_min':>11}{'hit@1':>8}{'abstain':>9}{'avg':>7}")
    for name, alpha, dmin, hit, ab in results:
        print(f"{name:<16}{alpha!s:>7}{dmin!s:>11}{hit:>8.3f}{ab:>9.3f}{(hit + ab) / 2:>7.3f}")
    hybrid = [x for x in results if x[0] == "hybrid-convex"]
    best = max(hybrid, key=lambda x: ((x[3] + x[4]) / 2, x[3], -x[2]))
    print(f"BEST convex: alpha={best[1]} dense_min={best[2]} hit@1={best[3]:.3f} abstain={best[4]:.3f}")


if __name__ == "__main__":
    main()
