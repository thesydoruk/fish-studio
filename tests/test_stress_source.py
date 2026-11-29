"""The line's original text settles words that can be stressed two ways."""

from pathlib import Path

from fish_studio.config import StressConfig
from fish_studio.server.app import JsonSynthesisRequest
from fish_studio.stress_source import (
    load_source_cues,
    reaccent_by_source,
    reaccent_from_source,
)
from fish_studio.textnorm import prepare_synthesis_text

_TABLE = Path(__file__).resolve().parents[1] / "configs" / "stress_source_cues.txt"


def _table(tmp_path: Path, body: str) -> str:
    path = tmp_path / "cues.txt"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_the_original_picks_the_reading(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "ро́бот{а,и} : robot* bot\nробо́т{а,и} : work* job\n"))
    assert (
        reaccent_by_source("Ці робо́ти такі тупі.", "Those robots are so daft.", cues)
        == "Ці ро́боти такі тупі."
    )
    assert (
        reaccent_by_source("Виявлено робота.", "Incoming robot detected.", cues)
        == "Виявлено ро́бота."
    )
    assert (
        reaccent_by_source("Тут ще роботи й роботи.", "This place needs a lot of work.", cues)
        == "Тут ще робо́ти й робо́ти."
    )


def test_cues_of_both_readings_or_of_none_change_nothing(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "ро́боти : robot*\nробо́ти : work*\n"))
    both = "Вони працюють, а робо́ти стоять."
    assert reaccent_by_source(both, "They work while the robots stand idle.", cues) == both
    none = "Робо́ти тут вистачає."
    assert reaccent_by_source(none, "There is plenty to do here.", cues) == none
    assert reaccent_by_source(none, "", cues) == none


def test_a_cue_is_a_whole_word_in_any_case_and_a_phrase_is_words_in_a_row(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "ро́боти : bot bots\nробо́ти : work day_shift\n"))
    marked = "Робо́ти."
    assert reaccent_by_source(marked, "BOTS!", cues) == "Ро́боти."
    # «bottle» and «robots» do not hold the word «bot».
    assert reaccent_by_source(marked, "A bottle for the robots.", cues) == marked
    assert reaccent_by_source("Ро́боти.", "The day  shift is over.", cues) == "Робо́ти."
    assert reaccent_by_source("Ро́боти.", "Shift the day.", cues) == "Ро́боти."


def test_capitals_and_compounds_are_kept(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "ро́бот{а,и} : robot*\nробо́т{а,и} : work\n"))
    assert reaccent_by_source("РОБО́ТИ! Робо́ти-охоронці.", "Robots! Robot guards.", cues) == (
        "РО́БОТИ! Ро́боти-охоронці."
    )


def test_a_reading_can_name_the_words_it_cannot_follow(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "ро́боту : robot* ! в таку\nробо́ту : work* job\n"))
    assert (
        reaccent_by_source(
            "Втручання в робо́ту ро́бота заборонено.", "Do not tamper with the robot.", cues
        )
        == "Втручання в робо́ту ро́бота заборонено."
    )
    assert (
        reaccent_by_source(
            "Чому б не дати робо́ту самому розібратися?", "Why not let the robot deal with it?", cues
        )
        == "Чому б не дати ро́боту самому розібратися?"
    )
    # A comma between the two words: they do not stand together.
    assert (
        reaccent_by_source("Не в, робо́ту дай.", "Give it to the robot.", cues)
        == "Не в, ро́боту дай."
    )


def test_a_missing_table_and_a_bad_line_are_not_errors(tmp_path: Path) -> None:
    assert load_source_cues(str(tmp_path / "absent.txt")).forms == {}
    cues = load_source_cues(
        _table(tmp_path, "# comment\nроботи : robot\nро́бо́ти : robot\nро́боти :\nро́боти : robot\n")
    )
    assert list(cues.forms) == ["роботи"]
    assert len(cues.forms["роботи"]) == 1


def test_the_config_names_the_table_and_its_language(tmp_path: Path) -> None:
    config = StressConfig(source_cues_path=_table(tmp_path, "ро́боти : robot*\nробо́ти : work\n"))
    marked = "Робо́ти."
    assert reaccent_from_source(marked, "Robots.", config) == "Ро́боти."
    assert reaccent_from_source(marked, "Robots.", config, source_language="en-US") == "Ро́боти."
    assert reaccent_from_source(marked, "Roboty.", config, source_language="pl") == marked
    assert reaccent_from_source(marked, None, config) == marked
    assert reaccent_from_source(marked, "Robots.", StressConfig(source_cues_path="")) == marked
    off = StressConfig(enabled=False, source_cues_path=config.source_cues_path)
    assert reaccent_from_source(marked, "Robots.", off) == marked
    assert StressConfig().source_cues_path == "configs/stress_source_cues.txt"


def test_text_preparation_takes_the_original() -> None:
    config = StressConfig(
        lexicon_path="",
        variants_path="",
        defaults_path="",
        source_cues_path=str(_TABLE),
        disambiguation="dictionary",
        on_ambiguity="first",
    )
    plain = prepare_synthesis_text("Тут роботи.", language="uk", stress=config)
    robots = prepare_synthesis_text(
        "Тут роботи.", language="uk", stress=config, source_text="Robots about."
    )
    work = prepare_synthesis_text(
        "Тут роботи.", language="uk", stress=config, source_text="Work to do."
    )
    assert "ро́боти" in robots
    assert "робо́ти" in work
    assert plain in (robots, work)


def test_the_shipped_table_loads_whole() -> None:
    cues = load_source_cues(str(_TABLE))
    assert cues.forms
    for plain, readings in cues.forms.items():
        assert readings, plain
        for reading in readings:
            assert reading.stressed.count("\u0301") == 1, plain


def test_the_json_request_carries_the_original() -> None:
    body = JsonSynthesisRequest(
        text="Тут роботи.",
        speaker_wav_b64="AAAA",
        source_text="Robots about.",
        source_language="en",
    )
    assert body.source_text == "Robots about."
    assert JsonSynthesisRequest(text="Тут роботи.", speaker_wav_b64="AAAA").source_text is None


def test_a_reading_can_name_the_words_it_cannot_precede(tmp_path: Path) -> None:
    cues = load_source_cues(_table(tmp_path, "саму́ : itself herself ! ту > вершину смерть\n"))
    assert (
        reaccent_by_source("Гірше за са́му битву.", "Worse than the battle itself.", cues)
        == "Гірше за саму́ битву."
    )
    # «на саму вершину» is the very top, whatever else the line says.
    kept = "Злетиш на са́му вершину."
    assert reaccent_by_source(kept, "You'll find yourself at the top itself.", cues) == kept
    # A comma after the form: the next word does not stand with it.
    assert (
        reaccent_by_source("Про са́му, вершину.", "About it itself, the top.", cues)
        == "Про саму́, вершину."
    )
