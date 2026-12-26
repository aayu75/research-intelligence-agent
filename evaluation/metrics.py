"""Retrieval metrics against the golden set, with bootstrap confidence intervals.

Relevance rule (independent of how the text was chunked): a chunk satisfies an evidence
item if it is from the same document, its pages overlap the item's page range, and its
text contains every string in `must_contain`.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence

from app.ingestion.chunk_models import Chunk

K_VALUES = (1, 3, 5, 10)
METRIC_NAMES = [f"recall@{k}" for k in K_VALUES] + ["coverage@5", "mrr@10", "ndcg@10"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def matches(item: dict, chunk: Chunk) -> bool:
    if chunk.document_name != item["document"]:
        return False
    low, high = item["pages"]
    if chunk.page_end < low or chunk.page_start > high:
        return False
    text = _norm(chunk.text)
    return all(_norm(term) in text for term in item["must_contain"])


def count_matching(item: dict, corpus: Sequence[Chunk]) -> int:
    return sum(matches(item, chunk) for chunk in corpus)


def evidence_ranks(evidence: Sequence[dict], ranked: Sequence[Chunk]) -> list[int | None]:
    """For each evidence item: 1-based rank of the first chunk satisfying it, else None."""
    return [
        next((rank for rank, chunk in enumerate(ranked, 1) if matches(item, chunk)), None)
        for item in evidence
    ]


def question_metrics(evidence: Sequence[dict], ranked: Sequence[Chunk], corpus_relevant: int) -> dict:
    """Metrics for one question.

    recall@k    share of evidence items found in the top k (comparison questions have 2-3 items)
    coverage@5  1 if every evidence item is found in the top 5
    mrr@10      1 / rank of the first relevant chunk (0 if none in the top 10)
    ndcg@10     binary-relevance nDCG; corpus_relevant = relevant chunks in the whole corpus
    """
    ranked = list(ranked)[:10]
    ranks = evidence_ranks(evidence, ranked)
    out = {
        f"recall@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in K_VALUES
    }
    out["coverage@5"] = float(all(r is not None and r <= 5 for r in ranks))
    found = [r for r in ranks if r is not None]
    out["mrr@10"] = 1.0 / min(found) if found else 0.0
    gains = [1.0 if any(matches(item, chunk) for item in evidence) else 0.0 for chunk in ranked]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(corpus_relevant, 10)))
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    return out


# --------------------------------------------------------------------------- statistics


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """95% confidence interval of the mean by resampling questions with replacement."""
    values = list(values)
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    size = len(values)
    means = sorted(sum(values[rng.randrange(size)] for _ in range(size)) / size for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def summarize(values: Sequence[float]) -> dict:
    values = list(values)
    low, high = bootstrap_ci(values)
    return {
        "mean": sum(values) / len(values) if values else 0.0,
        "ci_lo": low,
        "ci_hi": high,
        "n": len(values),
    }


def paired_difference(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over the same questions with a bootstrap CI. 'significant' means the
    95% interval excludes 0; with a small question set, small gaps usually are not."""
    diffs = [x - y for x, y in zip(a, b)]
    low, high = bootstrap_ci(diffs, n=n, seed=seed)
    mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
    return {"mean_diff": mean_diff, "ci_lo": low, "ci_hi": high, "significant": low > 0 or high < 0}


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[index]