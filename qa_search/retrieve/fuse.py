"""Reciprocal Rank Fusion.

RRF combines ranked lists using ranks only:

    score(d) = sum over lists of  weight_i / (K + rank_i(d))

Preferred here over a weighted sum of raw scores because BM25 scores are
unbounded and corpus-dependent while cosine scores sit in [-1, 1]. Any blend
weight tuned on one corpus silently mis-weights on the next, and the failure is
invisible -- results are merely slightly worse, never obviously broken. RRF has
no such coupling: it only needs the two retrievers to agree on what "rank 1"
means.

K = 60 is the value from the original Cormack et al. paper and is not sensitive;
it damps the difference between the top ranks so that one retriever's confident
first place cannot alone dominate the fusion.
"""

from __future__ import annotations

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[str, float]]],
    weights: dict[str, float] | None = None,
    k: int = RRF_K,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """Fuse named ranked lists into one.

    Args:
        ranked_lists: retriever name -> ``[(entry_id, score), ...]`` best-first.
            The scores are ignored; only position matters.
        weights: optional per-retriever multiplier. Defaults to 1.0 each.
        k: the RRF damping constant.
        top_n: truncate the fused list.

    Returns:
        ``[(entry_id, rrf_score), ...]`` best-first.
    """
    weights = weights or {}
    fused: dict[str, float] = {}
    for name, ranked in ranked_lists.items():
        weight = weights.get(name, 1.0)
        for rank, (entry_id, _score) in enumerate(ranked, start=1):
            fused[entry_id] = fused.get(entry_id, 0.0) + weight / (k + rank)

    out = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return out[:top_n] if top_n else out


def rank_map(ranked: list[tuple[str, float]]) -> dict[str, int]:
    """entry_id -> 1-based rank, for explain output."""
    return {entry_id: i for i, (entry_id, _) in enumerate(ranked, start=1)}
