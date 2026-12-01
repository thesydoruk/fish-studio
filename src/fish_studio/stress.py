"""Ukrainian lexical stress marking, shared by dataset prep and synthesis.

Ukrainian stress is lexical: it cannot be derived from spelling, so a TTS model
has to memorise it per word form. s2-pro honours U+0301 (combining acute) in its
input text and ignores the spacing acute U+00B4, which makes explicit marks a
reliable way to fix stress on words the model never learned -- including
domain vocabulary that no audiobook corpus contains.

The marking itself lives in the uk-stress package (github.com/thesydoruk/uk-stress):
the dictionary pass, the homonym and context rules, and the general lexicon and
tables. This module applies it with the project's StressConfig, lays the
project files from ``configs/`` (names and game vocabulary) over the package's
built-in ones, and adds the acoustic fallback for dataset clips.

Marked text only sounds natural once the model has been fine-tuned on marked
transcripts, so training text and synthesis input must be marked identically.
Both paths go through this module for that reason, and the uk-stress version is
pinned to a tag in pyproject.toml: a new version can mark differently.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import uk_stress.marks as _marks
from uk_stress import (
    COMBINING_ACUTE,
    StressVariants,
    apply_lexicon,
    apply_stress_marks,
    has_stress_marks,
    load_defaults,
    load_lexicon,
    load_variants,
    normalize_uk_text,
    strip_stress_marks,
)

if TYPE_CHECKING:
    from fish_studio.config import StressConfig

# Internals other project modules use: stress_source.py reads words the same
# way, scripts/audit_text_prep.py batches the Stanza pipeline.
_WORD_RE = _marks._WORD_RE
_casefold_key = _marks._casefold_key
_match_case = _marks._match_case
_install_cpu_stanza_pipeline = _marks._install_cpu_stanza_pipeline
_stressifier = _marks._stressifier

__all__ = [
    "COMBINING_ACUTE",
    "StressVariants",
    "apply_lexicon",
    "apply_stress_marks",
    "has_stress_marks",
    "load_defaults",
    "load_lexicon",
    "load_variants",
    "normalize_uk_text",
    "noun_genders",
    "stress_tables",
    "stressify",
    "strip_stress_marks",
]


def _overlay(path: str | None) -> tuple[str, ...]:
    path = (path or "").strip()
    return (path,) if path else ()


def stress_tables(config: StressConfig) -> tuple[dict[str, str], StressVariants, StressVariants]:
    """Lexicon, variants and defaults: the uk-stress built-ins with the project files on top."""
    return (
        load_lexicon(*_overlay(config.lexicon_path)),
        load_variants(*_overlay(config.variants_path)),
        load_defaults(*_overlay(config.defaults_path)),
    )


def noun_genders(text: str, config: StressConfig) -> dict[int, str]:
    """Feminine and neuter nouns of ``text`` as Stanza sees them: start offset → gender.

    Empty when stress marking is off or runs without Stanza.
    """
    if not config.enabled:
        return {}
    return _marks.noun_genders(
        text,
        on_ambiguity=config.on_ambiguity,
        disambiguation=config.disambiguation,
        prefer_cpu=config.prefer_cpu,
    )


def stressify(
    text: str,
    config: StressConfig,
    *,
    force: bool = False,
    audio_path: Path | str | None = None,
) -> str:
    """Apply stress marks according to project config, or pass text through.

    Text that already carries a mark is treated as marked before
    (``given="text"``): only the lexicon and context rules run over it, so
    repeated dataset passes stay idempotent.

    When ``audio_path`` is set and ``config.acoustic_fallback`` is enabled, words
    still unmarked after dictionary/Stanza/lexicon are read off the recording by
    forced alignment, and only marked where the verdict is confident.
    Synthesis callers omit ``audio_path``.
    """
    if not config.enabled:
        return text

    lexicon, variants, defaults = stress_tables(config)
    marked = apply_stress_marks(
        text,
        on_ambiguity=config.on_ambiguity,
        disambiguation=config.disambiguation,
        lexicon=lexicon,
        variants=variants,
        defaults=defaults,
        prefer_cpu=config.prefer_cpu,
        force=force,
        given="text",
    )
    if audio_path is not None and config.acoustic_fallback:
        from fish_studio.stress_align import fill_stress_from_audio

        marked = fill_stress_from_audio(
            marked,
            audio_path,
            min_margin=config.acoustic_margin,
            device=config.acoustic_device,
        )
    return marked
