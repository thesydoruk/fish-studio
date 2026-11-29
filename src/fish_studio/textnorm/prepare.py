"""Shared TTS text preparation: number expansion then stress marking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fish_studio.textnorm.expand_uk_numbers import expand_uk_numbers, should_expand_numbers
from fish_studio.stress import noun_genders, stressify
from fish_studio.stress_source import reaccent_from_source

if TYPE_CHECKING:
    from fish_studio.config import StressConfig


def prepare_synthesis_text(
    text: str,
    *,
    language: str | None,
    stress: StressConfig,
    source_text: str | None = None,
    source_language: str | None = None,
) -> str:
    """Expand UK numerals, then stress-mark. Order matches training-export orthography.

    ``source_text`` is the line in the language it was translated from, when the
    caller has it: it settles the words the stress pass can read two ways.
    """
    prepared = text.strip()
    if should_expand_numbers(language):
        # The noun after «1» or «2» decides одна / одне / дві; Stanza knows its gender.
        prepared = expand_uk_numbers(
            prepared, noun_genders=lambda value: noun_genders(value, stress)
        )
    marked = stressify(prepared, stress)
    return reaccent_from_source(marked, source_text, stress, source_language=source_language)
