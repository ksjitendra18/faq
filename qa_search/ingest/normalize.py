"""Text normalization shared by index time and query time.

This module is a contract, not a utility. The same ``Normalizer`` instance
configuration must be used when building the lexical index and when running a
query -- if the two diverge, recall degrades in ways that are invisible until
someone reads the tokenized text by hand.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

_WS = re.compile(r"\s+")
# Keep intra-word punctuation that carries meaning in FAQ corpora: error codes
# (E-4021), versions (v2.1), hyphenated product names. Strip the rest.
_PUNCT = re.compile(r"[^\w\s\-./]+", re.UNICODE)
_TOKEN = re.compile(r"[\w\-./]+", re.UNICODE)


class Normalizer:
    """NFKC + casefold + synonym expansion, with optional typo correction.

    Synonym expansion is *additive*: the original term is kept alongside its
    expansion so that an exact match on the original still scores. Replacing
    instead of appending would destroy the exact-match signal that BM25 is here
    to provide in the first place.
    """

    def __init__(
        self,
        synonyms: dict[str, list[str]] | None = None,
        speller=None,
    ) -> None:
        # Stored lowercased for lookup against already-casefolded tokens.
        # Keys are str()-coerced because YAML parses bare numeric keys such as
        # `429:` and `2fa:` inconsistently -- one becomes an int, the other a str.
        self.synonyms = {
            str(k).casefold(): [str(v).casefold() for v in vs]
            for k, vs in (synonyms or {}).items()
        }
        # Multi-word keys need phrase matching rather than token lookup.
        self._phrase_keys = sorted(
            (k for k in self.synonyms if " " in k), key=len, reverse=True
        )
        self.speller = speller

    # -- construction ----------------------------------------------------

    @classmethod
    def from_config(
        cls,
        synonyms_path: str | Path | None = None,
        vocabulary: set[str] | None = None,
    ) -> "Normalizer":
        """Build from a synonyms YAML file, optionally with a SymSpell speller.

        ``vocabulary`` is the set of terms that actually occur in the corpus. A
        speller is only created when it is supplied, because correcting toward a
        generic English dictionary mangles product names.
        """
        synonyms: dict[str, list[str]] = {}
        if synonyms_path and Path(synonyms_path).exists():
            raw = yaml.safe_load(Path(synonyms_path).read_text(encoding="utf-8"))
            for key, vals in (raw or {}).items():
                synonyms[key] = vals if isinstance(vals, list) else [vals]

        speller = None
        if vocabulary:
            speller = _build_speller(vocabulary)
        return cls(synonyms=synonyms, speller=speller)

    # -- pipeline --------------------------------------------------------

    def basic(self, text: str) -> str:
        """NFKC + casefold + punctuation and whitespace cleanup. No expansion."""
        text = unicodedata.normalize("NFKC", text)
        text = text.casefold()
        text = _PUNCT.sub(" ", text)
        return _WS.sub(" ", text).strip()

    def tokens(self, text: str) -> list[str]:
        return _TOKEN.findall(self.basic(text))

    def expand(self, text: str) -> str:
        """Full normalization: basic + phrase synonyms + token synonyms.

        Used for both indexed fields and queries.
        """
        base = self.basic(text)

        extras: list[str] = []
        for phrase in self._phrase_keys:
            if phrase in base:
                extras.extend(self.synonyms[phrase])

        toks = _TOKEN.findall(base)
        for tok in toks:
            if tok in self.synonyms:
                extras.extend(self.synonyms[tok])

        parts = [base, *extras]
        return _WS.sub(" ", " ".join(parts)).strip()

    def correct_query(self, text: str) -> str:
        """Typo-correct query tokens that are absent from the corpus vocabulary.

        Never applied to indexed text -- the corpus defines what is spelled
        correctly, so correcting it against itself is a no-op at best.
        """
        if self.speller is None:
            return text
        out: list[str] = []
        for tok in _TOKEN.findall(self.basic(text)):
            out.append(self._correct_token(tok))
        return " ".join(out)

    def _correct_token(self, tok: str) -> str:
        # In-vocabulary tokens are correct by definition. Short tokens are left
        # alone: edit distance is meaningless at length <= 3.
        if self.speller is None or len(tok) <= 3 or tok in self.speller.words:
            return tok
        suggestions = self.speller.lookup(tok, self.speller.verbosity, max_edit_distance=2)
        return suggestions[0].term if suggestions else tok

    def query(self, text: str) -> str:
        """The query-side entry point: correct, then expand."""
        return self.expand(self.correct_query(text))


def _build_speller(vocabulary: set[str]):
    """Create a SymSpell instance over the corpus vocabulary, if installed."""
    try:
        from symspellpy import SymSpell, Verbosity
    except ImportError:
        return None

    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    for term in vocabulary:
        sym.create_dictionary_entry(term, 1)
    # Attach what _correct_token needs so the caller stays decoupled from symspellpy.
    sym.verbosity = Verbosity.CLOSEST
    sym.words_set = vocabulary
    return _SpellerAdapter(sym, vocabulary)


class _SpellerAdapter:
    """Thin wrapper giving the speller a stable interface."""

    def __init__(self, sym, vocabulary: set[str]) -> None:
        self._sym = sym
        self.words = vocabulary
        self.verbosity = sym.verbosity

    def lookup(self, term: str, verbosity, max_edit_distance: int = 2):
        return self._sym.lookup(term, verbosity, max_edit_distance=max_edit_distance)
