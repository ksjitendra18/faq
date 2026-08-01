"""Dense retrieval: local bi-encoder embeddings + ANN search.

Covers the failure mode BM25 cannot: a query that shares no vocabulary with the
entry it should match ("my card got rejected" vs "Why was my payment declined?").

Two vectors-per-entry design:

* one vector per *question phrasing* (canonical plus every alternate), because
  question-to-question similarity is the strongest signal in FAQ retrieval and a
  long answer body dilutes it;
* one vector for ``question + answer[:512]``, which recovers entries whose match
  only exists in the answer text (error codes, product names, procedures).

All vectors live in one index with a row -> entry_id map. Scores collapse to one
row per entry by max, so an entry with many phrasings gets more chances to be
retrieved but still occupies a single result slot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qa_search.schema import QAEntry

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained with an asymmetric instruction: queries get the prefix,
# indexed passages never do. Applying it to passages measurably hurts recall.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

ANSWER_CHARS = 512
# Under this many vectors, exact search is fast enough that HNSW's recall loss
# and tuning burden buy nothing.
EXACT_INDEX_THRESHOLD = 100_000


@dataclass
class DenseConfig:
    model_name: str = DEFAULT_MODEL
    batch_size: int = 64
    normalize: bool = True


class DenseIndex:
    """Bi-encoder index with FAISS when available, exact numpy otherwise."""

    def __init__(self, dir_path: str | Path, config: DenseConfig | None = None) -> None:
        self.dir = Path(dir_path)
        self.config = config or DenseConfig()
        self._model = None
        self._faiss_index = None
        self._matrix: np.ndarray | None = None
        self._row_to_entry: list[str] = []

    # -- model -----------------------------------------------------------

    @property
    def model(self):
        """Load the encoder lazily; after the first download it is fully local."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "dense retrieval needs sentence-transformers: "
                    "pip install -e .[dense]"
                ) from exc
            self._model = SentenceTransformer(self.config.model_name)
        return self._model

    def _uses_bge_prefix(self) -> bool:
        return "bge" in self.config.model_name.lower()

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if self._uses_bge_prefix():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        return self._encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
        )
        return np.asarray(vecs, dtype=np.float32)

    # -- build -----------------------------------------------------------

    def build(self, entries: list[QAEntry]) -> int:
        """Encode the corpus and write the index to disk. Returns vector count."""
        texts: list[str] = []
        row_to_entry: list[str] = []
        for entry in entries:
            for phrasing in entry.questions:
                texts.append(phrasing)
                row_to_entry.append(entry.entry_id)
            texts.append(f"{entry.question} {entry.answer[:ANSWER_CHARS]}")
            row_to_entry.append(entry.entry_id)

        vectors = self.encode_passages(texts)
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "vectors.npy", vectors)
        (self.dir / "rows.json").write_text(
            json.dumps({"row_to_entry": row_to_entry, "model": self.config.model_name}),
            encoding="utf-8",
        )

        faiss = _try_faiss()
        if faiss is not None:
            index = _make_faiss_index(faiss, vectors)
            faiss.write_index(index, str(self.dir / "faiss.index"))

        self._matrix = vectors
        self._row_to_entry = row_to_entry
        return len(texts)

    # -- load ------------------------------------------------------------

    def load(self) -> "DenseIndex":
        meta = json.loads((self.dir / "rows.json").read_text(encoding="utf-8"))
        self._row_to_entry = meta["row_to_entry"]
        # The index is only meaningful under the model that produced it.
        self.config.model_name = meta.get("model", self.config.model_name)

        faiss = _try_faiss()
        faiss_path = self.dir / "faiss.index"
        if faiss is not None and faiss_path.exists():
            self._faiss_index = faiss.read_index(str(faiss_path))
        else:
            self._matrix = np.load(self.dir / "vectors.npy")
        return self

    @property
    def exists(self) -> bool:
        return (self.dir / "rows.json").exists()

    # -- search ----------------------------------------------------------

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        """Return ``(entry_id, cosine_score)`` ranked best-first, deduped by entry."""
        if not self._row_to_entry:
            self.load()

        qvec = self.encode_queries([query])
        # Over-fetch: several rows can belong to one entry, so k rows can collapse
        # to far fewer than k distinct entries.
        depth = min(k * 4, len(self._row_to_entry))

        if self._faiss_index is not None:
            scores, idx = self._faiss_index.search(qvec, depth)
            pairs = zip(idx[0].tolist(), scores[0].tolist())
        else:
            sims = (self._matrix @ qvec[0]).astype(np.float32)
            top = np.argpartition(-sims, min(depth, len(sims) - 1))[:depth]
            top = top[np.argsort(-sims[top])]
            pairs = ((int(i), float(sims[i])) for i in top)

        best: dict[str, float] = {}
        for row, score in pairs:
            if row < 0:
                continue  # FAISS pads short result sets with -1
            entry_id = self._row_to_entry[row]
            if score > best.get(entry_id, -2.0):
                best[entry_id] = score

        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]


def _try_faiss():
    try:
        import faiss

        return faiss
    except ImportError:
        return None


def _make_faiss_index(faiss, vectors: np.ndarray):
    """Exact inner product for small corpora, HNSW beyond the threshold.

    Vectors are L2-normalized at encode time, so inner product is cosine.
    """
    dim = vectors.shape[1]
    if len(vectors) < EXACT_INDEX_THRESHOLD:
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
    index.add(vectors)
    return index
