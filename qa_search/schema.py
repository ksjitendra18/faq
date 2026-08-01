"""Core record type for the corpus."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(slots=True)
class QAEntry:
    """One FAQ entry: a canonical question, its answer, and any alternate phrasings.

    ``entry_id`` is the unit of retrieval. Alternate phrasings get their own
    embedding vectors but all map back to this single id, so an entry can never
    occupy more than one slot in the result list.
    """

    entry_id: str
    question: str
    answer: str
    alt_questions: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    source: str = ""

    @property
    def questions(self) -> list[str]:
        """Canonical question first, then alternates."""
        return [self.question, *self.alt_questions]

    def to_dict(self) -> dict:
        return {
            "entry_id": self.entry_id,
            "question": self.question,
            "answer": self.answer,
            "alt_questions": self.alt_questions,
            "tags": self.tags,
            "source": self.source,
        }


def stable_id(question: str, answer: str) -> str:
    """Content-derived id, for corpora that ship without one.

    Deterministic across rebuilds so that a gold eval set stays valid as long as
    the underlying text is unchanged. Editing an entry's text mints a new id --
    that is intentional: a rewritten answer is a different answer.
    """
    digest = hashlib.sha1(f"{question}\x00{answer}".encode()).hexdigest()
    return digest[:16]
