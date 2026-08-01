"""Corpus loaders: JSONL, JSON array, and CSV -> QAEntry."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path

from qa_search.schema import QAEntry, stable_id

# Column/key aliases seen in real FAQ exports.
_Q_KEYS = ("question", "q", "title", "query", "prompt")
_A_KEYS = ("answer", "a", "body", "response", "content", "text")
_ALT_KEYS = ("alt_questions", "alternates", "paraphrases", "variants")


def load_corpus(path: str | Path) -> list[QAEntry]:
    """Load a corpus file, dispatching on extension.

    Entries missing a question or an answer are skipped -- a half-populated row
    pollutes the index and silently drags down eval numbers.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = _iter_jsonl(path)
    elif suffix == ".json":
        rows = _iter_json(path)
    elif suffix in (".csv", ".tsv"):
        rows = _iter_csv(path, delimiter="\t" if suffix == ".tsv" else ",")
    else:
        raise ValueError(f"unsupported corpus format: {path.suffix}")

    entries: list[QAEntry] = []
    seen: set[str] = set()
    for row in rows:
        entry = _to_entry(row, source=path.name)
        if entry is None or entry.entry_id in seen:
            continue
        seen.add(entry.entry_id)
        entries.append(entry)
    return entries


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _iter_json(path: Path) -> Iterator[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # Tolerate {"entries": [...]} / {"data": [...]} wrappers.
        for key in ("entries", "data", "items", "faqs"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("JSON corpus must be a list of objects")
    yield from data


def _iter_csv(path: Path, delimiter: str) -> Iterator[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh, delimiter=delimiter)


def _first(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _to_entry(row: dict, source: str) -> QAEntry | None:
    question = _first(row, _Q_KEYS)
    answer = _first(row, _A_KEYS)
    if not question or not answer:
        return None

    alts: list[str] = []
    for key in _ALT_KEYS:
        val = row.get(key)
        if isinstance(val, list):
            alts.extend(str(v).strip() for v in val if str(v).strip())
        elif isinstance(val, str) and val.strip():
            # CSV exports pack alternates into one pipe-delimited cell.
            alts.extend(p.strip() for p in val.split("|") if p.strip())

    tags = row.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]

    entry_id = str(row.get("entry_id") or row.get("id") or "").strip()
    if not entry_id:
        entry_id = stable_id(question, answer)

    return QAEntry(
        entry_id=entry_id,
        question=question,
        answer=answer,
        alt_questions=alts,
        tags=list(tags),
        source=str(row.get("source") or source),
    )


def build_vocabulary(entries: list[QAEntry], normalizer) -> set[str]:
    """Every token that occurs in the corpus -- the speller's dictionary."""
    vocab: set[str] = set()
    for entry in entries:
        for text in (*entry.questions, entry.answer):
            vocab.update(normalizer.tokens(text))
    return vocab
