"""Ablation harness: run the gold set through each stage combination.

The output table is the point of this file. It answers "did adding the embedding
model actually help *our* corpus", which is not knowable from published
benchmark numbers on someone else's data.

Read it as two columns of interest:
  R@50   -- retrieval ceiling. Should rise from bm25 to hybrid.
  nDCG@10 -- final ordering. Should rise sharply from hybrid to hybrid+rerank.
If R@50 does not move when dense is added, the dense stage is misconfigured
(usually: normalization divergence, or the bge query prefix applied to passages).
"""

from __future__ import annotations

import json
from pathlib import Path

from qa_search.eval.metrics import EvalResult, evaluate
from qa_search.retrieve.pipeline import SearchPipeline


def load_gold(path: str | Path) -> list[tuple[str, set[str]]]:
    """Load ``{"query": ..., "relevant": [entry_id, ...]}`` lines."""
    out: list[tuple[str, set[str]]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            relevant = row.get("relevant") or row.get("entry_ids") or []
            if isinstance(relevant, str):
                relevant = [relevant]
            if row.get("query") and relevant:
                out.append((row["query"], set(relevant)))
    return out


def run_config(
    pipeline: SearchPipeline, gold: list[tuple[str, set[str]]], mode: str, depth: int = 50
) -> EvalResult:
    results = [(pipeline.search_ids(q, mode=mode, top_k=depth), rel) for q, rel in gold]
    return evaluate(results)


def format_table(rows: dict[str, EvalResult]) -> str:
    if not rows:
        return "(no results)"
    metrics = list(next(iter(rows.values())).as_row().keys())
    width = max(len(name) for name in rows) + 2

    lines = ["config".ljust(width) + "".join(m.rjust(10) for m in metrics)]
    lines.append("-" * len(lines[0]))
    for name, res in rows.items():
        row = res.as_row()
        lines.append(
            name.ljust(width) + "".join(f"{row[m]:10.3f}" for m in metrics)
        )
    return "\n".join(lines)


def find_failures(
    pipeline: SearchPipeline,
    gold: list[tuple[str, set[str]]],
    mode: str,
    limit: int = 10,
) -> list[tuple[str, set[str], list[str]]]:
    """Queries whose correct entry never reached rank 1 -- the work queue.

    Most quality gains come from reading these, not from swapping models.
    """
    failures = []
    for query, relevant in gold:
        ranked = pipeline.search_ids(query, mode=mode, top_k=5)
        if not ranked or ranked[0] not in relevant:
            failures.append((query, relevant, ranked))
        if len(failures) >= limit:
            break
    return failures
