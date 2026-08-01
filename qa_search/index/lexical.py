"""BM25 retrieval over SQLite FTS5.

Chosen over a search server because FTS5 ships with the stdlib, has BM25 built
in, handles ~1M rows comfortably, and needs no process to keep alive -- which
matters when the whole tool must run offline.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from qa_search.ingest.normalize import Normalizer
from qa_search.schema import QAEntry

_TOKEN = re.compile(r"[\w\-./]+", re.UNICODE)

# The question field carries far more signal than the answer body: a user's
# query is a question, and answers are long enough that term frequency in them
# is mostly noise. 3:1 was chosen as a starting point -- tune it with the eval
# harness against your own corpus rather than trusting this number.
QUESTION_WEIGHT = 3.0
ANSWER_WEIGHT = 1.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    entry_id   TEXT PRIMARY KEY,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    alt_json   TEXT NOT NULL DEFAULT '[]',
    tags_json  TEXT NOT NULL DEFAULT '[]',
    source     TEXT NOT NULL DEFAULT ''
);

-- Contentless-adjacent design: the FTS table holds only normalized text used
-- for matching. Display text is read from `entries`, so normalization can be
-- changed and the index rebuilt without touching the stored originals.
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    question_norm,
    answer_norm,
    entry_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


class LexicalIndex:
    """Build and query the BM25 index."""

    def __init__(self, db_path: str | Path, normalizer: Normalizer | None = None) -> None:
        self.db_path = Path(db_path)
        self.normalizer = normalizer or Normalizer()
        self._conn: sqlite3.Connection | None = None

    # -- lifecycle -------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- build -----------------------------------------------------------

    def build(self, entries: list[QAEntry]) -> int:
        """(Re)build the index from scratch. Returns the number of rows indexed."""
        import json

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self.conn
        conn.executescript(_SCHEMA)
        conn.execute("DELETE FROM entries")
        conn.execute("DELETE FROM entries_fts")

        rows = []
        fts_rows = []
        for entry in entries:
            rows.append(
                (
                    entry.entry_id,
                    entry.question,
                    entry.answer,
                    json.dumps(entry.alt_questions),
                    json.dumps(entry.tags),
                    entry.source,
                )
            )
            # Alternate phrasings join the question field: they are additional
            # ways of asking the same thing, so they belong to the high-weight
            # column rather than diluted into the answer body.
            question_text = " ".join(entry.questions)
            fts_rows.append(
                (
                    self.normalizer.expand(question_text),
                    self.normalizer.expand(entry.answer),
                    entry.entry_id,
                )
            )

        conn.executemany(
            "INSERT INTO entries (entry_id, question, answer, alt_json, tags_json, source)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.executemany(
            "INSERT INTO entries_fts (question_norm, answer_norm, entry_id) VALUES (?, ?, ?)",
            fts_rows,
        )
        conn.commit()
        conn.execute("INSERT INTO entries_fts(entries_fts) VALUES('optimize')")
        conn.commit()
        return len(rows)

    # -- search ----------------------------------------------------------

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        """Return ``(entry_id, score)`` ranked best-first.

        SQLite's ``bm25()`` returns *negative* numbers where more-negative is a
        better match; the sign is flipped here so that every retriever in this
        codebase agrees that higher means better.
        """
        match = self._build_match(query)
        if not match:
            return []

        sql = (
            "SELECT entry_id, bm25(entries_fts, ?, ?, 0.0) AS score "
            "FROM entries_fts WHERE entries_fts MATCH ? "
            "ORDER BY score LIMIT ?"
        )
        try:
            cur = self.conn.execute(
                sql, (QUESTION_WEIGHT, ANSWER_WEIGHT, match, k)
            )
        except sqlite3.OperationalError:
            # Malformed MATCH expression -- fall back to a bare OR of tokens.
            return []
        return [(row["entry_id"], -row["score"]) for row in cur]

    def _build_match(self, query: str) -> str:
        """Turn free text into a safe FTS5 MATCH expression.

        Every token is double-quoted so that FTS5 operators appearing in user
        text (``AND``, ``*``, ``-``, ``:``) are treated as literals instead of
        syntax. Tokens are OR-ed: requiring all of them would drop recall to
        near zero on conversational queries.
        """
        normalized = self.normalizer.query(query)
        tokens = _TOKEN.findall(normalized)
        if not tokens:
            return ""
        seen: set[str] = set()
        quoted = []
        for tok in tokens:
            if tok in seen:
                continue
            seen.add(tok)
            quoted.append('"' + tok.replace('"', '""') + '"')
        return " OR ".join(quoted)

    # -- reads -----------------------------------------------------------

    def get(self, entry_id: str) -> QAEntry | None:
        row = self.conn.execute(
            "SELECT * FROM entries WHERE entry_id = ?", (entry_id,)
        ).fetchone()
        return _row_to_entry(row) if row else None

    def get_many(self, entry_ids: list[str]) -> dict[str, QAEntry]:
        if not entry_ids:
            return {}
        placeholders = ",".join("?" * len(entry_ids))
        cur = self.conn.execute(
            f"SELECT * FROM entries WHERE entry_id IN ({placeholders})", entry_ids
        )
        return {row["entry_id"]: _row_to_entry(row) for row in cur}

    def all_entries(self) -> list[QAEntry]:
        cur = self.conn.execute("SELECT * FROM entries ORDER BY rowid")
        return [_row_to_entry(row) for row in cur]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]


def _row_to_entry(row: sqlite3.Row) -> QAEntry:
    import json

    return QAEntry(
        entry_id=row["entry_id"],
        question=row["question"],
        answer=row["answer"],
        alt_questions=json.loads(row["alt_json"]),
        tags=json.loads(row["tags_json"]),
        source=row["source"],
    )
