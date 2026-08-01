"""Retrieval metrics.

Two families, measuring different stages:

* ``recall@k`` at large k judges the *retrieval* stages -- can the candidate set
  even contain the right answer? A reranker cannot recover what retrieval
  dropped, so this is the ceiling on final quality.
* ``MRR@10`` / ``nDCG@10`` judge the *ordering* -- given a good candidate set,
  does the right entry reach the top? This is what the cross-encoder moves.

Reporting only one of the two hides which stage is at fault.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class EvalResult:
    n_queries: int
    recall_at: dict[int, float]
    mrr_at_10: float
    ndcg_at_10: float

    def as_row(self) -> dict[str, float]:
        row: dict[str, float] = {f"R@{k}": v for k, v in sorted(self.recall_at.items())}
        row["MRR@10"] = self.mrr_at_10
        row["nDCG@10"] = self.ndcg_at_10
        return row


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant entries appearing in the top k."""
    if not relevant:
        return 0.0
    hits = len(set(ranked[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    """Reciprocal rank of the first relevant entry, 0 if none in the top k."""
    for i, entry_id in enumerate(ranked[:k], start=1):
        if entry_id in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    """Binary-gain nDCG. Rewards placing relevant entries higher, not merely present."""
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, entry_id in enumerate(ranked[:k], start=1)
        if entry_id in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(
    results: list[tuple[list[str], set[str]]],
    recall_ks: tuple[int, ...] = (1, 5, 10, 50),
) -> EvalResult:
    """Aggregate per-query metrics into corpus-level means."""
    if not results:
        return EvalResult(0, {k: 0.0 for k in recall_ks}, 0.0, 0.0)

    n = len(results)
    recalls = {
        k: sum(recall_at_k(r, rel, k) for r, rel in results) / n for k in recall_ks
    }
    return EvalResult(
        n_queries=n,
        recall_at=recalls,
        mrr_at_10=sum(mrr_at_k(r, rel, 10) for r, rel in results) / n,
        ndcg_at_10=sum(ndcg_at_k(r, rel, 10) for r, rel in results) / n,
    )
