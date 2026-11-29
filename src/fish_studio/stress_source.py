"""Pick the reading of a two-way word from the line's original text.

«Роботи» is «ро́боти» (robots) or «робо́ти» (work). The tagger reads both as
the noun «робота», and the words around rarely settle it; the English the line
was translated from does. A client that holds the original may send it with a
synthesis request (``source_text``), and ``configs/stress_source_cues.txt``
lists, for such word forms, the source words that point to each reading.

A word is re-marked only when the original holds cues of exactly one of its
readings. Cues of both («work on the robots») or of none leave whatever the
stress pass decided, so a request without the original, or a word outside the
table, is marked exactly as before.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from fish_studio.stress import COMBINING_ACUTE, _WORD_RE, _casefold_key, _match_case

if TYPE_CHECKING:
    from fish_studio.config import StressConfig

_LOGGER = logging.getLogger(__name__)

# «ро́бот{а,у,и}» stands for «ро́бота», «ро́боту», «ро́боти».
_ENDINGS_RE = re.compile(r"^([^{}]*)\{([^{}]*)\}$")
# In a table line, the words after this sign cannot stand right before the reading,
_NOT_AFTER = "!"
# and the words after this one cannot stand right after it.
_NOT_BEFORE = ">"


@dataclass(frozen=True, slots=True)
class _Reading:
    stressed: str
    cues: re.Pattern[str]
    not_after: frozenset[str] = frozenset()
    """Words that rule this reading out when one stands right before the form:
    «в роботу» is never the dative of «робот»."""
    not_before: frozenset[str] = frozenset()
    """Words that rule it out when one stands right after the form: «на саму вершину» is
    the very top, whatever else the line says about itself."""


@dataclass(frozen=True, slots=True)
class SourceCues:
    """Readings of two-way word forms and the source words that point to each."""

    forms: dict[str, tuple[_Reading, ...]] = field(default_factory=dict)
    """Plain word form → its readings."""

    def reading(self, word: str, source: str, before: str = "", after: str = "") -> str | None:
        """The stressed spelling the original points to, or None when it does not decide.

        ``before`` and ``after`` are the plain words standing right before and right after
        ``word``, if any.
        """
        readings = self.forms.get(_casefold_key(word))
        if not readings:
            return None
        found = [
            reading.stressed
            for reading in readings
            if before not in reading.not_after
            and after not in reading.not_before
            and reading.cues.search(source)
        ]
        return found[0] if len(found) == 1 else None


_NO_CUES = SourceCues()


def _expand(entry: str) -> list[str]:
    match = _ENDINGS_RE.match(entry)
    if not match:
        return [entry]
    return [match.group(1) + ending.strip() for ending in match.group(2).split(",")]


def _cue_pattern(cues: list[str]) -> re.Pattern[str]:
    """Whole words, any case; ``robot*`` takes any ending, ``_`` joins the words of a phrase."""
    parts = []
    for cue in cues:
        any_ending = cue.endswith("*")
        words = [re.escape(word) for word in cue.rstrip("*").split("_") if word]
        if not words:
            continue
        parts.append(r"\s+".join(words) + (r"[a-z]*" if any_ending else ""))
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(parts) + r")(?![A-Za-z])", re.IGNORECASE)


@lru_cache(maxsize=8)
def load_source_cues(path: str) -> SourceCues:
    """Read the table; a missing file is an empty table.

    One reading per line: stressed word forms, a colon, the cues, and optionally
    ``!`` with the words the reading cannot follow and ``>`` with the words it cannot
    precede. Two lines under one stressed spelling collect the cues of both.
    """
    file_path = Path(path)
    if not file_path.is_file():
        return _NO_CUES
    collected: dict[str, dict[str, tuple[list[str], set[str], set[str]]]] = {}
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        entries, _, rest = line.partition(":")
        rest, _, next_text = rest.partition(_NOT_BEFORE)
        cue_text, _, blocked_text = rest.partition(_NOT_AFTER)
        cues = cue_text.split()
        blocked = {_casefold_key(word) for word in blocked_text.split()}
        blocked_next = {_casefold_key(word) for word in next_text.split()}
        stressed_forms = [form for entry in entries.split() for form in _expand(entry)]
        if not cues or not stressed_forms:
            _LOGGER.warning("stress source cues %s:%d: forms and cues expected", file_path, line_no)
            continue
        for stressed in stressed_forms:
            if stressed.count(COMBINING_ACUTE) != 1:
                _LOGGER.warning(
                    "stress source cues %s:%d: exactly one U+0301 expected, skipped: %s",
                    file_path,
                    line_no,
                    stressed,
                )
                continue
            readings = collected.setdefault(_casefold_key(stressed), {})
            known_cues, known_blocked, known_next = readings.setdefault(
                stressed.casefold(), ([], set(), set())
            )
            known_cues.extend(cues)
            known_blocked.update(blocked)
            known_next.update(blocked_next)
    forms = {
        plain: tuple(
            _Reading(stressed, _cue_pattern(cues), frozenset(blocked), frozenset(blocked_next))
            for stressed, (cues, blocked, blocked_next) in readings.items()
        )
        for plain, readings in collected.items()
    }
    return SourceCues(forms)


def reaccent_by_source(text: str, source: str, cues: SourceCues) -> str:
    """Re-mark the words of ``text`` whose reading ``source`` decides."""
    if not text or not source.strip() or not cues.forms:
        return text

    matches = list(_WORD_RE.finditer(text))
    out: list[str] = []
    last = 0
    before = ""
    for at, match in enumerate(matches):
        word = match.group(0)
        # Only spaces between the two words: a comma or a full stop separates them.
        if text[last : match.start()].strip():
            before = ""
        following = matches[at + 1] if at + 1 < len(matches) else None
        after = (
            _casefold_key(following.group(0).split("-")[0])
            if following and not text[match.end() : following.start()].strip()
            else ""
        )
        pieces = word.split("-")
        for index, piece in enumerate(pieces):
            nxt = _casefold_key(pieces[index + 1]) if index + 1 < len(pieces) else after
            stressed = cues.reading(piece, source, before, nxt) if piece else None
            pieces[index] = _match_case(piece, stressed) if stressed else piece
            before = _casefold_key(piece)
        out.append(text[last : match.start()])
        out.append("-".join(pieces))
        last = match.end()
    out.append(text[last:])
    return "".join(out)


def reaccent_from_source(
    text: str,
    source: str | None,
    config: StressConfig,
    *,
    source_language: str | None = None,
) -> str:
    """The same with the table and its language taken from the project config."""
    path = (config.source_cues_path or "").strip()
    if not config.enabled or not path or not source or not source.strip():
        return text
    wanted = (config.source_cues_language or "").strip().casefold()
    given = (source_language or "").strip().casefold()
    # The table is written for one source language; an original in another decides nothing.
    if given and wanted and re.split(r"[-_]", given)[0] != wanted:
        return text
    return reaccent_by_source(text, source, load_source_cues(str(Path(path).resolve())))
