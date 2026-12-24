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
import os
from typing import Any

import numpy as np

from evals.run_evals import DATASETS, load_cases
from mf_agent.retrieval import FastEmbedEmbedder, Retriever, load_articles

FUSIONS = ["convex", "convex_mm", "rrf"]
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]
DENSE_MINS = [0.0, 0.5, 0.55, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7]
KEYWORD_MINS = [0.05, 0.1, 0.15, 0.2, 0.3]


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
    rows = []
    for mode in ("keyword", "dense"):
        r = Retriever(articles, mode=mode, embedder=embedder if mode != "keyword" else None)
        rows.append({"setting": mode, "fusion": "-", "alpha": "-", "dense_min": "-", "keyword_min": "-",
                     **dict(zip(("hit", "abstain"), evaluate(r, cases), strict=True))})
    for fusion, alpha, dmin, kmin in itertools.product(FUSIONS, ALPHAS, DENSE_MINS, KEYWORD_MINS):
        if fusion == "rrf" and alpha != ALPHAS[0]:
            continue  # alpha is unused by rank fusion
        r = Retriever(articles, mode="hybrid", embedder=embedder, fusion=fusion, alpha=alpha,
                      dense_min=dmin, keyword_min=kmin)
        hit, ab = evaluate(r, cases)
        rows.append({"setting": "hybrid", "fusion": fusion, "alpha": alpha, "dense_min": dmin,
                     "keyword_min": kmin, "hit": hit, "abstain": ab})
    for r in rows:
        r["avg"] = (r["hit"] + r["abstain"]) / 2
    hybrid = [r for r in rows if r["setting"] == "hybrid"]
    # Best average; ties go to the higher hit rate, then to the lower (less strict) thresholds.
    best = max(hybrid, key=lambda r: (round(r["avg"], 6), r["hit"], -r["dense_min"], -r["keyword_min"]))
    top = sorted(hybrid, key=lambda r: -r["avg"])[:10]
    lines = ["| setting | fusion | alpha | dense_min | keyword_min | hit@1 | abstain | avg |", "|---" * 8 + "|"]
    for r in rows[:2] + top:
        lines.append(f"| {r['setting']} | {r['fusion']} | {r['alpha']} | {r['dense_min']} | {r['keyword_min']} "
                     f"| {r['hit']:.3f} | {r['abstain']:.3f} | {r['avg']:.3f} |")
    best_line = (f"BEST: fusion={best['fusion']} alpha={best['alpha']} dense_min={best['dense_min']} "
                 f"keyword_min={best['keyword_min']} hit@1={best['hit']:.3f} abstain={best['abstain']:.3f}")
    print("\n".join(lines))
    print(best_line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("### Retrieval tuning (dev set)\n\n" + "\n".join(lines) + f"\n\n`{best_line}`\n\n")


if __name__ == "__main__":
    main()
