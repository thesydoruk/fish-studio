"""Stress marking as the project applies it: StressConfig, the project files, dataset idempotency.

The marking rules and the general lexicon and tables are tested in the uk-stress
package; these tests cover what this repository adds on top: the names and game
vocabulary in configs/, the config, and the adapter in fish_studio.stress.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fish_studio.config import StressConfig
from fish_studio.stress import COMBINING_ACUTE, _match_case, has_stress_marks, stressify

_ROOT = Path(__file__).resolve().parents[1]
_LEXICON = _ROOT / "configs" / "stress_lexicon.txt"
_VARIANTS = _ROOT / "configs" / "stress_variants.txt"
_DEFAULTS = _ROOT / "configs" / "stress_defaults.txt"

pytest.importorskip("ukrainian_word_stress")


def test_disabled_config_leaves_text_alone() -> None:
    text = "Я знайшов ліхтарик."

    assert stressify(text, StressConfig(enabled=False, lexicon_path="")) == text
    assert has_stress_marks(stressify(text, StressConfig(enabled=True, lexicon_path="")))


def test_config_defaults_are_deterministic() -> None:
    # 'auto' would switch to Stanza whenever that package is present, which would
    # let training and synthesis mark the same sentence differently.
    config = StressConfig()

    assert config.disambiguation == "dictionary"
    assert config.on_ambiguity == "skip"
    assert config.enabled is True
    assert config.prefer_cpu is True
    assert config.acoustic_fallback is True
    assert config.lexicon_path == "configs/stress_lexicon.txt"


def test_lexicon_overrides_dictionary(tmp_path: Path) -> None:
    lex = tmp_path / "lex.txt"
    lex.write_text(f"ральф\tра{COMBINING_ACUTE}льф\n", encoding="utf-8")

    marked = stressify(
        "Ральф увійшов.",
        StressConfig(enabled=True, lexicon_path=str(lex), disambiguation="dictionary"),
    )
    assert f"Ра{COMBINING_ACUTE}льф" in marked


def test_lexicon_file_marks_unambiguous_words() -> None:
    marked = stressify(
        "Ральф сказав йому про Емоджин. Стіна стоїть на заході. Не хочу бути стукачем. Все скінчено. Активуйте їх. Система має працювати. Я рятував усіх. Відтоді я присягнув.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    # One syllable: nothing to mark, and the lexicon no longer tries.
    assert "Ральф" in marked
    assert f"йому{COMBINING_ACUTE}" in marked
    assert f"Е{COMBINING_ACUTE}моджин" in marked
    assert f"Стіна{COMBINING_ACUTE}" in marked
    assert f"за{COMBINING_ACUTE}ході" in marked
    assert f"стукаче{COMBINING_ACUTE}м" in marked
    assert f"скі{COMBINING_ACUTE}нчено" in marked
    assert f"Активу{COMBINING_ACUTE}йте" in marked
    assert f"працюва{COMBINING_ACUTE}ти" in marked
    assert f"рятува{COMBINING_ACUTE}в" in marked
    assert f"Відто{COMBINING_ACUTE}ді" in marked


def test_lexicon_file_covers_full_audit_names() -> None:
    marked = stressify(
        "Кейті і Еврару в Конкорда. Салемська відьма з Салема.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Ке{COMBINING_ACUTE}йті" in marked
    assert f"Евра{COMBINING_ACUTE}ру" in marked
    assert f"Ко{COMBINING_ACUTE}нкорда" in marked
    assert f"Са{COMBINING_ACUTE}лемська" in marked
    assert f"Са{COMBINING_ACUTE}лема" in marked
    assert f"Сале{COMBINING_ACUTE}мська" not in marked


def test_lexicon_keeps_capitals_inside_a_name() -> None:
    assert _match_case("Волт-Тек", f"волт-те{COMBINING_ACUTE}к") == f"Волт-Те{COMBINING_ACUTE}к"
    assert _match_case("ДіМА", f"ді{COMBINING_ACUTE}ма") == f"Ді{COMBINING_ACUTE}МА"
    marked = stressify(
        "Говорить Волт-Тек. ДіМА чекає у Фар-Гарбор.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Волт-Те{COMBINING_ACUTE}к" in marked
    assert f"Ді{COMBINING_ACUTE}МА" in marked
    assert f"Фар-Га{COMBINING_ACUTE}рбор" in marked


def test_lexicon_file_marks_names_and_words_the_dictionary_lacks() -> None:
    marked = stressify(
        "Її звати Цірі. Кого шукає Ґеральт у Даймонд-сіті? Жахоморфи на Акілі.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    for word in ("Її́", "Ці́рі", "Кого́", "Ґе́ральт", "Да́ймонд-", "Жахомо́рфи", "Акі́лі"):
        assert word in marked, word


def test_stressify_reads_the_variants_table_from_the_config() -> None:
    config = StressConfig(
        enabled=True,
        lexicon_path=str(_LEXICON),
        variants_path=str(_VARIANTS),
        disambiguation="dictionary",
    )
    assert stressify("Мабуть, так.", config) == "Мабу́ть, так."
    assert StressConfig().variants_path == "configs/stress_variants.txt"


def test_stressify_reads_the_defaults_table_from_the_config() -> None:
    config = StressConfig(
        enabled=True,
        lexicon_path="",
        defaults_path=str(_DEFAULTS),
        disambiguation="dictionary",
    )
    assert stressify("Дякую.", config) == "Дя́кую."
    assert StressConfig().defaults_path == "configs/stress_defaults.txt"


def test_overlay_file_can_still_force_a_reading(tmp_path: Path) -> None:
    lex = tmp_path / "lex.txt"
    lex.write_text(f"тома\tтома{COMBINING_ACUTE}\n", encoding="utf-8")

    marked = stressify(
        "том тома",
        StressConfig(enabled=True, lexicon_path=str(lex), disambiguation="dictionary"),
    )
    assert f"тома{COMBINING_ACUTE}" in marked


def test_marked_text_is_left_alone_apart_from_the_lexicon() -> None:
    # Dataset passes run over already-marked .lab text; they must not re-mark it.
    partial = f"Танцюва{COMBINING_ACUTE}ти вона не вміла"
    config = StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary")

    assert stressify(partial, config) == partial
    assert stressify(partial, config, force=True) != partial


def test_project_names_sit_on_top_of_the_builtin_lexicon() -> None:
    config = StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary")
    marked = stressify("Ми сказали йому про Емоджин.", config)

    assert f"Е{COMBINING_ACUTE}моджин" in marked  # configs/stress_lexicon.txt
    assert f"йому{COMBINING_ACUTE}" in marked  # uk-stress built-in lexicon


def test_empty_paths_keep_the_builtin_tables() -> None:
    config = StressConfig(enabled=True, lexicon_path="", variants_path="", defaults_path="")
    marked = stressify("Ми сказали йому про Емоджин. Мабуть. Дякую.", config)

    assert f"йому{COMBINING_ACUTE}" in marked
    assert f"Е{COMBINING_ACUTE}моджин" not in marked
    assert f"Мабу{COMBINING_ACUTE}ть" in marked
    assert f"Дя{COMBINING_ACUTE}кую" in marked
