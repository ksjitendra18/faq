"""Cross-encoder reranking.

A bi-encoder embeds query and passage independently, so it can never model
term-level interaction between them -- it only ever compares two summaries. A
cross-encoder reads the pair jointly and scores it, which is why it is
substantially more accurate and also why it cannot be precomputed: the score
does not exist until the query arrives.

That cost is the reason for the funnel. Scoring 50 candidates is ~50 forward
passes (tens of milliseconds on CPU for a 6-layer model); scoring a 1M-entry
corpus is not a thing anyone does.
"""

from __future__ import annotations

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cross-encoders are trained on short passages. Feeding a 4KB answer wastes
# compute on tokens past the truncation point and dilutes the signal.
PASSAGE_CHARS = 512


class CrossEncoderReranker:
    """Wraps a sentence-transformers CrossEncoder with lazy loading."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "reranking needs sentence-transformers: pip install -e .[dense]"
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p[:PASSAGE_CHARS]) for p in passages]
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        return [float(s) for s in scores]

    def rerank(
        self, query: str, candidates: list[tuple[str, str]]
    ) -> list[tuple[str, float]]:
        """Rerank ``[(entry_id, passage_text), ...]``, best-first.

        Note the scores are raw logits, not probabilities -- they are comparable
        within one query's candidate set but not across queries. Calibrate the
        confidence threshold on held-out data rather than assuming a scale.
        """
        if not candidates:
            return []
        ids = [c[0] for c in candidates]
        scores = self.score(query, [c[1] for c in candidates])
        return sorted(zip(ids, scores), key=lambda kv: kv[1], reverse=True)


def build_passage(question: str, answer: str) -> str:
    """The text shown to the cross-encoder for one entry."""
    return f"{question} {answer}"
