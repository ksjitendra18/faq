"""The search pipeline: retrieve -> fuse -> rerank -> gate.

The ``mode`` parameter exists so the eval harness can run every stage
combination against the same indexes. Being able to say "the reranker adds
+14 nDCG on our corpus" -- rather than assuming it does -- is what keeps this
design honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from qa_search.index.lexical import LexicalIndex
from qa_search.ingest.normalize import Normalizer
from qa_search.retrieve.fuse import rank_map, reciprocal_rank_fusion
from qa_search.retrieve.rerank import CrossEncoderReranker, build_passage
from qa_search.schema import QAEntry

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")

# Stage widths. Retrieval depth is generous because a candidate dropped here can
# never be recovered; rerank depth is tight because it is the expensive stage.
RETRIEVE_K = 100
RERANK_K = 50


@dataclass
class SearchResult:
    entry: QAEntry
    score: float
    explain: dict[str, float | int | None] = field(default_factory=dict)


@dataclass
class SearchConfig:
    mode: str = "hybrid+rerank"
    retrieve_k: int = RETRIEVE_K
    rerank_k: int = RERANK_K
    top_k: int = 10
    # Below this reranker score, the pipeline reports low confidence rather than
    # presenting a wrong answer as if it were right. Calibrate with
    # `qa-search calibrate`; None disables the gate.
    min_score: float | None = None
    lexical_weight: float = 1.0
    dense_weight: float = 1.0


class SearchPipeline:
    def __init__(
        self,
        index_dir: str | Path = "data/index",
        config: SearchConfig | None = None,
        synonyms_path: str | Path | None = "config/synonyms.yaml",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.config = config or SearchConfig()
        self.normalizer = Normalizer.from_config(synonyms_path)
        self.lexical = LexicalIndex(self.index_dir / "lexical.db", self.normalizer)
        self._dense = None
        self._reranker = None

    # -- lazy stages -----------------------------------------------------

    @property
    def dense(self):
        if self._dense is None:
            from qa_search.index.dense import DenseIndex

            index = DenseIndex(self.index_dir / "dense")
            if not index.exists:
                raise RuntimeError(
                    f"no dense index at {self.index_dir / 'dense'} -- run "
                    "`qa-search build --source <corpus>` with the dense extra "
                    "installed, or use --mode bm25"
                )
            self._dense = index.load()
        return self._dense

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def has_dense(self) -> bool:
        from qa_search.index.dense import DenseIndex

        return DenseIndex(self.index_dir / "dense").exists

    # -- search ----------------------------------------------------------

    def search(
        self, query: str, mode: str | None = None, top_k: int | None = None
    ) -> list[SearchResult]:
        mode = mode or self.config.mode
        top_k = top_k or self.config.top_k
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

        lexical_hits: list[tuple[str, float]] = []
        dense_hits: list[tuple[str, float]] = []

        if mode in ("bm25", "hybrid", "hybrid+rerank"):
            lexical_hits = self.lexical.search(query, self.config.retrieve_k)
        if mode in ("dense", "hybrid", "hybrid+rerank"):
            dense_hits = self.dense.search(query, self.config.retrieve_k)

        if mode == "bm25":
            candidates = lexical_hits
        elif mode == "dense":
            candidates = dense_hits
        else:
            candidates = reciprocal_rank_fusion(
                {"lexical": lexical_hits, "dense": dense_hits},
                weights={
                    "lexical": self.config.lexical_weight,
                    "dense": self.config.dense_weight,
                },
            )

        lex_ranks = rank_map(lexical_hits)
        dense_ranks = rank_map(dense_hits)
        fused_ranks = rank_map(candidates)

        reranked: dict[str, float] | None = None
        if mode == "hybrid+rerank" and candidates:
            head = candidates[: self.config.rerank_k]
            entries = self.lexical.get_many([eid for eid, _ in head])
            pairs = [
                (eid, build_passage(entries[eid].question, entries[eid].answer))
                for eid, _ in head
                if eid in entries
            ]
            scored = self.reranker.rerank(query, pairs)
            reranked = dict(scored)
            # The tail keeps its fused order below every reranked candidate.
            tail = candidates[self.config.rerank_k :]
            candidates = scored + tail

        candidates = candidates[:top_k]
        entries = self.lexical.get_many([eid for eid, _ in candidates])

        results: list[SearchResult] = []
        for entry_id, score in candidates:
            entry = entries.get(entry_id)
            if entry is None:
                continue
            results.append(
                SearchResult(
                    entry=entry,
                    score=score,
                    explain={
                        "bm25_rank": lex_ranks.get(entry_id),
                        "dense_rank": dense_ranks.get(entry_id),
                        "fused_rank": fused_ranks.get(entry_id),
                        "rerank_score": (reranked or {}).get(entry_id),
                    },
                )
            )
        return results

    def search_ids(self, query: str, mode: str | None = None, top_k: int = 50) -> list[str]:
        """Entry ids only -- what the eval harness consumes."""
        return [r.entry.entry_id for r in self.search(query, mode=mode, top_k=top_k)]

    def is_confident(self, results: list[SearchResult]) -> bool:
        """Whether the top hit clears the calibrated threshold.

        Returning nothing is a better outcome than returning a confidently wrong
        answer: a user who sees "no match" rephrases, while a user shown a
        plausible-looking wrong answer acts on it.
        """
        if self.config.min_score is None or not results:
            return bool(results)
        top = results[0].explain.get("rerank_score")
        if top is None:
            top = results[0].score
        return float(top) >= self.config.min_score
