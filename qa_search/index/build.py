"""Index construction: corpus file -> lexical (+ optional dense) index."""

from __future__ import annotations

from pathlib import Path

from qa_search.index.lexical import LexicalIndex
from qa_search.ingest.load import build_vocabulary, load_corpus
from qa_search.ingest.normalize import Normalizer


def build_indexes(
    source: str | Path,
    index_dir: str | Path = "data/index",
    synonyms_path: str | Path | None = "config/synonyms.yaml",
    with_dense: bool = True,
    spell: bool = False,
    model_name: str | None = None,
) -> dict[str, int]:
    """Build every index from a corpus file. Returns per-index counts."""
    index_dir = Path(index_dir)
    entries = load_corpus(source)
    if not entries:
        raise ValueError(f"no usable entries in {source}")

    # The speller's dictionary is the corpus vocabulary, so it needs a
    # normalizer to tokenize with before the real one can be built.
    vocabulary = None
    if spell:
        vocabulary = build_vocabulary(entries, Normalizer())
    normalizer = Normalizer.from_config(synonyms_path, vocabulary=vocabulary)

    counts = {"entries": len(entries)}
    lexical = LexicalIndex(index_dir / "lexical.db", normalizer)
    counts["lexical_rows"] = lexical.build(entries)
    lexical.close()

    if with_dense:
        from qa_search.index.dense import DenseConfig, DenseIndex

        config = DenseConfig(model_name=model_name) if model_name else DenseConfig()
        dense = DenseIndex(index_dir / "dense", config)
        counts["dense_vectors"] = dense.build(entries)

    return counts
