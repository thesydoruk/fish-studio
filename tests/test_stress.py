"""Tests for Ukrainian stress marking."""

from __future__ import annotations

from pathlib import Path

import pytest

from fish_studio.config import StressConfig
from fish_studio.stress import (
    COMBINING_ACUTE,
    _dictionary_values,
    _is_name,
    _letter_core,
    _load_lexicon,
    _load_variants,
    _match_case,
    _preferred_homonym_accent,
    _reaccent_context_homonyms,
    _stress_dictionary,
    apply_lexicon,
    apply_stress_marks,
    has_stress_marks,
    normalize_uk_text,
    stressify,
    strip_stress_marks,
)

_LEXICON = Path(__file__).resolve().parents[1] / "configs" / "stress_lexicon.txt"
_VARIANTS = Path(__file__).resolve().parents[1] / "configs" / "stress_variants.txt"
_DEFAULTS = Path(__file__).resolve().parents[1] / "configs" / "stress_defaults.txt"

pytest.importorskip("ukrainian_word_stress")


def test_marks_are_combining_acute_not_spacing_acute() -> None:
    marked = apply_stress_marks("ліхтарик")

    # s2-pro honours U+0301 and ignores U+00B4, so the symbol choice is load-bearing.
    assert COMBINING_ACUTE in marked
    assert "\u00b4" not in marked
    assert marked.replace(COMBINING_ACUTE, "") == "ліхтарик"


def test_stress_lands_on_the_expected_vowel() -> None:
    assert apply_stress_marks("ліхтарик") == f"ліхта{COMBINING_ACUTE}рик"
    assert apply_stress_marks("ковпачків") == f"ковпачкі{COMBINING_ACUTE}в"


def test_marking_is_idempotent() -> None:
    once = apply_stress_marks("Я знайшов ліхтарик.")
    twice = apply_stress_marks(once)

    assert twice == once
    assert once.count(COMBINING_ACUTE) == twice.count(COMBINING_ACUTE)


def test_blank_text_is_passed_through() -> None:
    assert apply_stress_marks("") == ""
    assert apply_stress_marks("   ") == "   "


def test_heteronyms_stay_unmarked_by_default() -> None:
    # 'skip' is safer than guessing: an unmarked word falls back to the model's
    # own reading instead of being forced to a likely-wrong stress.
    assert not has_stress_marks(apply_stress_marks("броня"))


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


def test_normalize_restores_missing_apostrophes() -> None:
    assert normalize_uk_text("Памятаєте?") == "Пам'ятаєте?"
    assert normalize_uk_text("зявилася") == "з'явилася"
    assert normalize_uk_text("імя") == "ім'я"
    assert "'" in normalize_uk_text("зв’язок")  # curly → straight


def test_normalize_converts_spacing_acute_to_combining() -> None:
    assert normalize_uk_text("ліхта´рик") == f"ліхта{COMBINING_ACUTE}рик"


def test_force_remark_fills_previously_skipped_words() -> None:
    partial = f"Танцюва{COMBINING_ACUTE}ти вона не вміла"
    forced = apply_stress_marks(partial, force=True)

    assert has_stress_marks(forced)
    assert strip_stress_marks(forced) == strip_stress_marks(normalize_uk_text(partial))
    # Without force, partial marks freeze the sentence.
    assert apply_stress_marks(partial) == partial


def test_lexicon_overrides_dictionary(tmp_path: Path) -> None:
    lex = tmp_path / "lex.txt"
    lex.write_text(f"ральф\tра{COMBINING_ACUTE}льф\n", encoding="utf-8")

    marked = stressify(
        "Ральф увійшов.",
        StressConfig(enabled=True, lexicon_path=str(lex), disambiguation="dictionary"),
    )
    assert f"Ра{COMBINING_ACUTE}льф" in marked


def test_apply_lexicon_preserves_case() -> None:
    lexicon = {"ральф": f"ра{COMBINING_ACUTE}льф"}
    assert apply_lexicon("РАЛЬФ", lexicon) == f"РА{COMBINING_ACUTE}ЛЬФ"
    assert apply_lexicon("Ральф", lexicon) == f"Ра{COMBINING_ACUTE}льф"


def test_zviazok_masc_locative_prefers_final_vowel() -> None:
    parse = {
        "text": "зв'язку",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Loc|Gender=Masc|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 7


def test_zviazka_fem_accusative_prefers_stem() -> None:
    parse = {
        "text": "зв'язку",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Acc|Gender=Fem|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 4


def test_zviazkamy_masc_instrumental_prefers_ending() -> None:
    parse = {
        "text": "зв'язками",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Ins|Gender=Masc|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 7


def test_zviazkamy_fem_instrumental_prefers_stem() -> None:
    parse = {
        "text": "зв'язками",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Ins|Gender=Fem|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 4


def test_zviazok_unrelated_parse_has_no_preference() -> None:
    assert _preferred_homonym_accent({"text": "броня", "feats": "Gender=Fem"}) is None


def test_stanza_marks_na_zviazku_on_the_ending() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Волт-Тек на зв'язку!",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"зв'язку{COMBINING_ACUTE}" in marked
    assert f"зв'я{COMBINING_ACUTE}зку" not in marked


def test_stanza_keeps_zviazka_stress_on_the_stem() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks("зв'язка ключів", disambiguation="stanza", lexicon={})
    assert f"зв'я{COMBINING_ACUTE}зка" in marked


def test_stanza_marks_dating_zviazkamy_on_the_ending() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Вона бавиться випадковими зв'язками.",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"зв'язка{COMBINING_ACUTE}ми" in marked
    assert f"зв'я{COMBINING_ACUTE}зками" not in marked


def test_stanza_marks_povodylysya_on_the_stem() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Фінн і Боббі поводилися як покидьки.",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"пово{COMBINING_ACUTE}дилися" in marked
    assert f"поводи{COMBINING_ACUTE}лися" not in marked


def test_stanza_marks_cola_koly_on_the_stem() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Дай пляшку коли. Пляшка Нука-коли.",
        disambiguation="stanza",
        lexicon={},
    )
    assert marked.count(f"ко{COMBINING_ACUTE}ли") == 2
    assert f"коли{COMBINING_ACUTE}" not in marked


def test_stanza_marks_exclamatory_yaka_on_the_ending() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Яка жахлива людина може таке сказати?",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"Яка{COMBINING_ACUTE}" in marked
    assert f"Я{COMBINING_ACUTE}ка" not in marked


def test_stanza_marks_plural_ptakhy_on_the_ending() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "Я бачила, як птахи сідали на Corvega і спалахували полум'ям.",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"птахи{COMBINING_ACUTE}" in marked
    assert f"пта{COMBINING_ACUTE}хи" not in marked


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


def test_lexicon_overrides_skincheno_even_when_sentence_already_marked() -> None:
    lexicon = _load_lexicon(str(_LEXICON))
    already = f"Все{COMBINING_ACUTE} скінчено, не буду стукачем. Активуйте їх. Має працювати. Я рятував. Відтоді."
    marked = apply_lexicon(already, lexicon)
    assert f"скі{COMBINING_ACUTE}нчено" in marked
    assert f"стукаче{COMBINING_ACUTE}м" in marked
    assert f"Активу{COMBINING_ACUTE}йте" in marked
    assert f"працюва{COMBINING_ACUTE}ти" in marked
    assert f"рятува{COMBINING_ACUTE}в" in marked
    assert f"Відто{COMBINING_ACUTE}ді" in marked


def test_lexicon_marks_tata_zhyvi_koly_zseredyny() -> None:
    marked = stressify(
        "Пошукати маму і тата. Вони живі. Зсередини немає ручки. Витягніть мене.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"та{COMBINING_ACUTE}та" in marked
    assert f"живі{COMBINING_ACUTE}" in marked
    assert f"Зсере{COMBINING_ACUTE}дини" in marked
    assert f"Ви{COMBINING_ACUTE}тягніть" in marked


def test_lexicon_marks_pokydok_vidstrilyty_and_swears() -> None:
    marked = stressify(
        "Покидьок. Вам доведеться їх відстрілити. Нахуй і пиздець. Манда і ссикло. Ссикуняка.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"По{COMBINING_ACUTE}кидьок" in marked
    assert f"відстріли{COMBINING_ACUTE}ти" in marked
    assert f"На{COMBINING_ACUTE}хуй" in marked
    assert f"пизде{COMBINING_ACUTE}ць" in marked
    assert f"Манда{COMBINING_ACUTE}" in marked
    assert f"ссикло{COMBINING_ACUTE}" in marked
    assert f"Ссикуня{COMBINING_ACUTE}ка" in marked


def test_lexicon_marks_napruzhenyi() -> None:
    marked = stressify(
        "Напружений день у вас, чи не так?",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Напру{COMBINING_ACUTE}жений" in marked
    lexicon = _load_lexicon(str(_LEXICON))
    already = f"Напруже{COMBINING_ACUTE}ний день."
    assert f"Напру{COMBINING_ACUTE}жений" in apply_lexicon(already, lexicon)


def test_lexicon_marks_blukachi() -> None:
    marked = stressify(
        "Блукачі!",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Блукачі{COMBINING_ACUTE}" in marked
    lexicon = _load_lexicon(str(_LEXICON))
    already = f"Блу{COMBINING_ACUTE}качі!"
    assert f"Блукачі{COMBINING_ACUTE}" in apply_lexicon(already, lexicon)


def test_lexicon_marks_bovdury() -> None:
    marked = stressify(
        "Бовдури.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Бо{COMBINING_ACUTE}вдури" in marked
    lexicon = _load_lexicon(str(_LEXICON))
    already = f"Бовдури{COMBINING_ACUTE}."
    assert f"Бо{COMBINING_ACUTE}вдури" in apply_lexicon(already, lexicon)


def test_lexicon_marks_zamknenyi() -> None:
    marked = stressify(
        "Заходити у замкнений простір, переповнений болотниками?",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"за{COMBINING_ACUTE}мкнений" in marked
    lexicon = _load_lexicon(str(_LEXICON))
    already = f"замкне{COMBINING_ACUTE}ний простір"
    assert f"за{COMBINING_ACUTE}мкнений" in apply_lexicon(already, lexicon)


def test_hyphen_stem_lexicon_marks_second_part() -> None:
    lexicon = _load_lexicon(str(_LEXICON))
    assert apply_lexicon(f"коли{COMBINING_ACUTE}-небудь", lexicon) == (
        f"коли{COMBINING_ACUTE}-не{COMBINING_ACUTE}будь"
    )
    assert apply_lexicon(f"півде{COMBINING_ACUTE}нно-західних", lexicon) == (
        f"півде{COMBINING_ACUTE}нно-за{COMBINING_ACUTE}хідних"
    )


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


def test_ambiguous_former_lexicon_words_are_not_forced() -> None:
    # File used to pin one reading. Dictionary may still mark its own choice;
    # we must not override it to the old lexicon form.
    marked = apply_stress_marks("гуля тома будь-кого", disambiguation="dictionary", lexicon={})
    assert "гуля" in marked
    assert f"то{COMBINING_ACUTE}ма" not in marked
    assert f"будь-кого{COMBINING_ACUTE}" not in marked


def test_strilby_genitive_prefers_the_ending() -> None:
    parse = {
        "text": "стрільби",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Gen|Gender=Fem|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 8


def test_strilby_plural_prefers_the_stem() -> None:
    parse = {
        "text": "стрільби",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Nom|Gender=Fem|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 4


def test_pomylky_plural_prefers_the_ending() -> None:
    parse = {
        "text": "помилки",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Acc|Gender=Fem|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 7


def test_yaka_pronoun_prefers_the_ending() -> None:
    parse = {
        "text": "яка",
        "upos": "PRON",
        "feats": "Case=Nom|Gender=Fem|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 3


def test_yaka_noun_yak_prefers_the_stem() -> None:
    parse = {
        "text": "яка",
        "upos": "NOUN",
        "feats": "Animacy=Anim|Case=Gen|Gender=Masc|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 1


def test_ptakhy_plural_prefers_the_ending() -> None:
    parse = {
        "text": "птахи",
        "upos": "NOUN",
        "feats": "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 5


def test_ptakhy_genitive_ptakha_prefers_the_stem() -> None:
    parse = {
        "text": "птахи",
        "upos": "NOUN",
        "feats": "Animacy=Anim|Case=Gen|Gender=Fem|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 3


def test_zirky_plural_prefers_the_ending() -> None:
    parse = {
        "text": "зірки",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Nom|Gender=Fem|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 5


def test_koly_conjunction_prefers_the_ending() -> None:
    parse = {
        "text": "коли",
        "upos": "SCONJ",
        "feats": "",
    }
    assert _preferred_homonym_accent(parse) == 4


def test_drink_koli_keeps_stem_without_stanza() -> None:
    marked = apply_stress_marks("Дай пляшку коли.", disambiguation="dictionary", lexicon={})
    assert f"ко{COMBINING_ACUTE}ли" in marked


def test_context_marks_yak_animal_on_the_stem() -> None:
    marked = apply_stress_marks("Роги яка стирчать. Дай сіна яку.", disambiguation="dictionary")
    assert f"я{COMBINING_ACUTE}ка" in marked
    assert f"я{COMBINING_ACUTE}ку" in marked


def test_context_marks_batkiv_adjective_on_the_stem() -> None:
    marked = apply_stress_marks("Це батьків дім.", disambiguation="dictionary")
    assert f"ба{COMBINING_ACUTE}тьків" in marked
    noun = apply_stress_marks("Дім батьків зруйновано.", disambiguation="dictionary")
    assert f"ба{COMBINING_ACUTE}тьків" not in noun


def test_context_marks_zviazka_bundle_on_the_stem() -> None:
    bundle = apply_stress_marks(
        "Розв'яжи зв'язку ключів. Дві зв'язки гранат.", disambiguation="dictionary"
    )
    assert f"зв'я{COMBINING_ACUTE}зку" in bundle
    assert f"зв'я{COMBINING_ACUTE}зки" in bundle
    radio = apply_stress_marks("Немає зв'язку з базою.", disambiguation="dictionary")
    assert f"зв'язку{COMBINING_ACUTE}" in radio


def test_context_marks_zamok_lock_vs_castle() -> None:
    lock = apply_stress_marks("Спробуй зламати замок унизу.", disambiguation="dictionary")
    assert f"замо{COMBINING_ACUTE}к" in lock
    castle = apply_stress_marks("Будемо відбудовувати Замок.", disambiguation="dictionary")
    assert f"За{COMBINING_ACUTE}мок" in castle


def test_koly_noun_cola_prefers_the_stem() -> None:
    parse = {
        "text": "коли",
        "upos": "NOUN",
        "feats": "Animacy=Inan|Case=Gen|Gender=Fem|Number=Sing",
    }
    assert _preferred_homonym_accent(parse) == 2


def test_batkiv_noun_prefers_the_ending() -> None:
    parse = {
        "text": "батьків",
        "upos": "NOUN",
        "feats": "Animacy=Anim|Case=Gen|Gender=Masc|Number=Plur",
    }
    assert _preferred_homonym_accent(parse) == 6


def test_same_particle_prefers_the_first_vowel() -> None:
    parse = {
        "text": "саме",
        "upos": "PART",
        "feats": "",
    }
    assert _preferred_homonym_accent(parse) == 2


def test_vyslukhaly_plural_prefers_the_prefix() -> None:
    parse = {
        "text": "вислухали",
        "upos": "VERB",
        "feats": "Aspect=Perf|Mood=Ind|Number=Plur|Tense=Past|VerbForm=Fin",
    }
    assert _preferred_homonym_accent(parse) == 2


def test_povodylysya_plural_prefers_the_stem() -> None:
    parse = {
        "text": "поводилися",
        "upos": "VERB",
        "feats": "Aspect=Imp|Mood=Ind|Number=Plur|Tense=Past|VerbForm=Fin",
    }
    assert _preferred_homonym_accent(parse) == 4


def test_nasypaty_infinitive_prefers_the_thematic_vowel() -> None:
    parse = {
        "text": "насипати",
        "upos": "VERB",
        "feats": "Aspect=Perf|VerbForm=Inf",
    }
    assert _preferred_homonym_accent(parse) == 6


def test_stanza_marks_pochaly_nasypaty_on_the_ending() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")

    marked = apply_stress_marks(
        "щоб вони почали насипати болотникам гарячого свинцю",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"насипа{COMBINING_ACUTE}ти" in marked
    assert f"наси{COMBINING_ACUTE}пати" not in marked


def test_buty_infinitive_prefers_first_vowel() -> None:
    parse = {
        "text": "бути",
        "upos": "VERB",
        "feats": "Aspect=Imp|VerbForm=Inf",
    }
    assert _preferred_homonym_accent(parse) == 2


def test_buty_without_infinitive_tag_stays_undecided() -> None:
    assert _preferred_homonym_accent({"text": "бути", "upos": "NOUN", "feats": ""}) is None


def test_overlay_file_can_still_force_a_reading(tmp_path: Path) -> None:
    lex = tmp_path / "lex.txt"
    lex.write_text(f"тома\tтома{COMBINING_ACUTE}\n", encoding="utf-8")

    marked = stressify(
        "том тома",
        StressConfig(enabled=True, lexicon_path=str(lex), disambiguation="dictionary"),
    )
    assert f"тома{COMBINING_ACUTE}" in marked


def test_apostrophe_fix_enables_dictionary_mark() -> None:
    # Broken ASR form is OOV; restored form is in the stress dictionary.
    broken = apply_stress_marks("Памятаєте той столик?")
    assert "Пам'" in broken or "Пам'" in normalize_uk_text("Памятаєте")
    assert has_stress_marks(broken)


def _stanza_or_skip() -> None:
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")


def test_sentence_opening_word_takes_the_common_reading() -> None:
    # The dictionary also lists Мені, Тобі, Мене and Або as proper nouns stressed
    # on the first syllable, and the library took that row for any capital letter.
    marked = apply_stress_marks(
        "Мені це не подобається. Тобі теж. Мене не питали. Або ні. [sigh] Мені соромно."
    )
    assert marked.count(f"Мені{COMBINING_ACUTE}") == 2
    assert f"Тобі{COMBINING_ACUTE}" in marked
    assert f"Мене{COMBINING_ACUTE}" in marked
    assert f"Або{COMBINING_ACUTE}" in marked
    assert f"Ме{COMBINING_ACUTE}н" not in marked


def test_capital_inside_a_sentence_stays_a_proper_noun() -> None:
    # Lowercase «київ» is the genitive plural of «кий», stressed on the ї.
    marked = apply_stress_marks("Завтра ми їдемо у Київ.")
    assert f"Ки{COMBINING_ACUTE}їв" in marked


def test_lookup_takes_the_lowercase_row_unless_the_word_is_a_name() -> None:
    trie = _stress_dictionary()
    assert trie["Мені"] != trie["мені"]
    assert _dictionary_values(trie, "Мені") == trie["мені"]
    assert _dictionary_values(trie, "Мені", proper=True) == trie["Мені"]
    assert _dictionary_values(trie, "МЕНІ", proper=True) == trie["мені"]
    assert _dictionary_values(trie, "Щщщ") is None


def test_stanza_decides_what_is_a_name_and_position_does_without_it() -> None:
    assert _is_name({"upos": "PROPN"}, "Київ стоїть.", 0)
    assert not _is_name({"upos": "ADJ"}, "Це Багряний флот.", 4)
    assert not _is_name({}, "Мені треба йти.", 0)
    assert not _is_name({}, 'Він каже: "Мені треба йти".', 11)
    assert not _is_name({}, "[sigh] Мені треба йти.", 7)
    assert _is_name({}, "Завтра ми їдемо у Київ.", 18)


def test_letter_core_drops_punctuation_stuck_to_the_word() -> None:
    assert _letter_core("Гаразд..") == (0, "Гаразд")
    assert _letter_core("'пані'") == (1, "пані")
    assert _letter_core("м'яч") == (0, "м'яч")
    assert _letter_core("...") == (0, "")


def test_stanza_marks_words_with_punctuation_stuck_to_them() -> None:
    _stanza_or_skip()
    marked = apply_stress_marks(
        "Він сказав 'пані' і пішов. Гаразд.. Вибач..", disambiguation="stanza", lexicon={}
    )
    assert f"'па{COMBINING_ACUTE}ні'" in marked
    assert f"Гара{COMBINING_ACUTE}зд.." in marked
    assert f"Ви{COMBINING_ACUTE}бач.." in marked


def test_stanza_reads_capitalised_common_words_as_common_words() -> None:
    _stanza_or_skip()
    marked = apply_stress_marks(
        "Чому ти мовчиш? Уже пізно. Багряний флот напав на Новий Гомстед. Він поїхав у Київ.",
        disambiguation="stanza",
        lexicon={},
    )
    assert f"Чому{COMBINING_ACUTE}" in marked
    assert f"Уже{COMBINING_ACUTE}" in marked
    assert f"Багря{COMBINING_ACUTE}ний" in marked
    assert f"Нови{COMBINING_ACUTE}й" in marked
    assert f"Ки{COMBINING_ACUTE}їв" in marked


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


def test_lexicon_file_has_no_shadowed_or_one_syllable_entries() -> None:
    # A later line for the same word silently wins, and a word with one vowel
    # has nowhere to move its stress: the dictionary never marks those.
    vowels = set("аеєиіїоуюяАЕЄИІЇОУЮЯ")
    seen: dict[str, int] = {}
    for number, raw in enumerate(_LEXICON.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        source, _, target = line.partition("\t")
        key = strip_stress_marks(source).casefold()
        assert key not in seen, f"line {number} repeats line {seen[key]}"
        seen[key] = number
        plain = strip_stress_marks(target or source)
        if plain.endswith("*"):
            continue  # a stem: the forms it covers are longer
        assert "-" in plain or sum(ch in vowels for ch in plain) > 1, f"line {number}: {plain}"


def test_apostrophe_is_restored_only_where_the_dictionary_confirms_it() -> None:
    # «вюрм» is a word of its own; the old pattern made it «в'юрм».
    assert normalize_uk_text("Старий вюрм їсть мясо.") == "Старий вюрм їсть м'ясо."
    assert normalize_uk_text("розмальовка з вюрмами") == "розмальовка з вюрмами"


def test_restored_apostrophe_keeps_the_capitals_of_the_word() -> None:
    assert normalize_uk_text("Мясо. Пять. Вязень.") == "М'ясо. П'ять. В'язень."
    assert normalize_uk_text("МЯСО") == "М'ЯСО"


def test_spacing_acute_is_a_stress_mark_only_after_a_ukrainian_vowel() -> None:
    acute = chr(0xB4)
    assert normalize_uk_text(f"L{acute}Insulinde") == "L'Insulinde"
    assert normalize_uk_text(f"п{acute}ять") == "п'ять"
    assert normalize_uk_text(f"ліхта{acute}рик") == f"ліхта{COMBINING_ACUTE}рик"


def test_lexicon_pins_nuka_cola_and_two_undecided_words() -> None:
    marked = stressify(
        "Ага, маю Ядер-Колу. Пляшка Ядер-Коли краща за Ядер-Колою залитий стіл.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert f"Ага{COMBINING_ACUTE}," in marked
    assert f"ма{COMBINING_ACUTE}ю" in marked
    assert f"Я{COMBINING_ACUTE}дер-Ко{COMBINING_ACUTE}лу" in marked
    assert f"Я{COMBINING_ACUTE}дер-Ко{COMBINING_ACUTE}ли" in marked
    assert f"Я{COMBINING_ACUTE}дер-Ко{COMBINING_ACUTE}лою" in marked


def test_word_with_two_dictionary_accents_gets_one_mark() -> None:
    variants = _load_variants(str(_VARIANTS))

    # The dictionary lists both ма́буть and мабу́ть; the library wrote ма́бу́ть.
    assert apply_stress_marks("Мабуть, так.", variants=variants) == "Мабу́ть, так."
    assert apply_stress_marks("Він завжди тут.", variants=variants) == "Він за́вжди тут."
    assert apply_stress_marks("п'ять років", variants=variants) == "п'ять рокі́в"
    # A beginning covers the forms of the word.
    assert apply_stress_marks("корисна порада", variants=variants) == "кори́сна пора́да"
    # Each half of a hyphenated word keeps one mark.
    assert apply_stress_marks("по-простому", variants=variants) == "по-просто́му"
    # Without the table the dictionary's first accent stays, still one mark.
    assert apply_stress_marks("Мабуть, так.").count(COMBINING_ACUTE) == 1


def test_variants_entry_is_used_only_when_the_dictionary_offers_it(tmp_path: Path) -> None:
    table = tmp_path / "variants.txt"
    table.write_text("# comment\nмабуть\nмабу́ть\nма́бу́ть\nліхтари́к\nкори́сн*\n", encoding="utf-8")
    variants = _load_variants(str(table))

    # Lines without exactly one mark are skipped.
    assert variants.forms == {"мабуть": 4, "ліхтарик": 7}
    assert variants.beginnings == (("корисн", 4),)
    # «ліхтарик» has one accent in the dictionary: the table cannot move it.
    assert apply_stress_marks("ліхтарик", variants=variants) == "ліхта́рик"
    assert _load_variants(str(tmp_path / "missing.txt")).forms == {}


def test_variants_file_has_one_mark_per_entry_and_no_repeats() -> None:
    seen: set[str] = set()
    for raw in _VARIANTS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert line.count(COMBINING_ACUTE) == 1, line
        assert line not in seen, line
        seen.add(line)
    assert len(seen) > 100


def test_pronoun_after_a_preposition_takes_the_first_syllable() -> None:
    assert _reaccent_context_homonyms("Іди до мене́, у тебе́ є час.") == (
        "Іди до ме́не, у те́бе є час."
    )
    assert _reaccent_context_homonyms("Для цього́ треба час.") == "Для цьо́го треба час."
    assert _reaccent_context_homonyms("Річ у тому, на чому він стоїть.") == (
        "Річ у то́му, на чо́му він стоїть."
    )
    assert _reaccent_context_homonyms("До свого́ дому. Крім того́, є ще одне.") == (
        "До сво́го дому. Крім то́го, є ще одне."
    )
    # Without a preposition nothing moves.
    assert _reaccent_context_homonyms("Він бачив мене́. Тому́ що так.") == (
        "Він бачив мене́. Тому́ що так."
    )
    # A comma between the two: the word before is not this pronoun's preposition.
    assert _reaccent_context_homonyms("Я за, тебе́ теж питали.") == "Я за, тебе́ теж питали."


def test_second_pronoun_follows_the_first_only_in_the_same_case() -> None:
    assert _reaccent_context_homonyms("До всього́ цього́ ще далеко.") == (
        "До всьо́го цьо́го ще далеко."
    )
    assert _reaccent_context_homonyms("Без мене́ тебе́ б уже не було.") == (
        "Без ме́не тебе́ б уже не було."
    )


def test_each_other_is_stressed_on_the_first_syllable() -> None:
    assert _reaccent_context_homonyms("Вони розуміли одне одного.") == (
        "Вони розуміли одне о́дного."
    )
    assert _reaccent_context_homonyms("Дивляться один на одного.") == "Дивляться один на о́дного."
    assert _reaccent_context_homonyms("Допомагати один одному.") == "Допомагати один о́дному."
    # One of several is not the pair.
    assert _reaccent_context_homonyms("До одного з них.") == "До одно́го з них."


def test_negative_pronoun_before_an_infinitive_without_ne_is_predicative() -> None:
    assert _reaccent_context_homonyms("Я ні́чого не скажу.") == "Я нічо́го не скажу."
    assert _reaccent_context_homonyms("Мені нічого сказати.") == "Мені ні́чого сказати."
    assert _reaccent_context_homonyms("Мені більше нічого тобі сказати.") == (
        "Мені більше ні́чого тобі сказати."
    )
    # «Не» in the clause: the usual negative, whatever follows.
    assert _reaccent_context_homonyms("Я не хочу ні́кого вбивати.") == "Я не хочу ніко́го вбивати."
    assert _reaccent_context_homonyms("Ніколи не кажи ніколи.") == "Ніко́ли не кажи ніко́ли."
    assert _reaccent_context_homonyms("Мені ніколи балакати.") == "Мені ні́коли балакати."
    assert _reaccent_context_homonyms("Їм нікуди тікати.") == "Їм ні́куди тікати."
    # «Проти» only looks like an infinitive.
    assert _reaccent_context_homonyms("Нічого проти.") == "Нічо́го проти."


def test_komu_roky_shkoda_strakhu_follow_the_words_around_them() -> None:
    assert _reaccent_context_homonyms("Кому це треба? На кому вина?") == (
        "Кому́ це треба? На ко́му вина?"
    )
    assert _reaccent_context_homonyms("Два роки тому. Ці роки минули.") == (
        "Два ро́ки тому. Ці роки́ минули."
    )
    assert _reaccent_context_homonyms("Шкода, що так. Супутня шкода в межах.") == (
        "Шкода́, що так. Супутня шко́да в межах."
    )
    assert _reaccent_context_homonyms("Шкода від радіації.") == "Шко́да від радіації."
    assert _reaccent_context_homonyms("Від страху тремтить. Живе у страху.") == (
        "Від стра́ху тремтить. Живе у страху́."
    )


def test_lexicon_fixes_yoho_and_vidbuvaietsia() -> None:
    marked = stressify(
        "Що відбувається з його домом?",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    assert "відбува́ється" in marked
    assert "його́" in marked


def test_stressify_reads_the_variants_table_from_the_config() -> None:
    config = StressConfig(
        enabled=True,
        lexicon_path=str(_LEXICON),
        variants_path=str(_VARIANTS),
        disambiguation="dictionary",
    )
    assert stressify("Мабуть, так.", config) == "Мабу́ть, так."
    assert StressConfig().variants_path == "configs/stress_variants.txt"


def test_heteronym_takes_its_usual_reading_from_the_defaults_table() -> None:
    defaults = _load_variants(str(_DEFAULTS))

    # Without the table the dictionary's two readings leave the word bare.
    assert not has_stress_marks(apply_stress_marks("дякую"))
    assert apply_stress_marks("Дякую, усі тут.", defaults=defaults) == "Дя́кую, усі́ тут."
    assert apply_stress_marks("Вона була там.", defaults=defaults) == "Вона́ була́ там."
    # A beginning covers the forms of a word.
    assert apply_stress_marks("правильне слово", defaults=defaults) == "пра́вильне сло́во"
    # A word with one reading is not touched by the table.
    assert apply_stress_marks("ліхтарик", defaults=defaults) == "ліхта́рик"


def test_defaults_entry_must_be_a_reading_the_dictionary_lists(tmp_path: Path) -> None:
    table = tmp_path / "defaults.txt"
    table.write_text("дякую́\n", encoding="utf-8")

    assert not has_stress_marks(apply_stress_marks("дякую", defaults=_load_variants(str(table))))


def test_defaults_file_has_one_mark_per_entry_and_no_repeats() -> None:
    seen: set[str] = set()
    for raw in _DEFAULTS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert line.count(COMBINING_ACUTE) == 1, line
        assert line not in seen, line
        seen.add(line)
    assert len(seen) > 200


def test_lexicon_stem_marks_a_name_in_its_cases(tmp_path: Path) -> None:
    lex = tmp_path / "lexicon.txt"
    lex.write_text("да́ймонд*\nда́нс*\nці́рі\n", encoding="utf-8")
    lexicon = _load_lexicon(str(lex))

    assert apply_lexicon("Даймонд, Даймонда, ДАЙМОНДУ", lexicon) == "Да́ймонд, Да́ймонда, ДА́ЙМОНДУ"
    assert apply_lexicon("у Даймонд-сіті", lexicon) == "у Да́ймонд-сіті"
    # One syllable has nowhere to put a mark; a long tail is another word.
    assert apply_lexicon("Данс і Дансом", lexicon) == "Данс і Да́нсом"
    assert apply_lexicon("даймондівський", lexicon) == "даймондівський"
    # A word that already has its mark keeps it.
    assert apply_lexicon("Даймо́нда", lexicon) == "Даймо́нда"
    assert apply_lexicon("Цірі", lexicon) == "Ці́рі"


def test_lexicon_file_marks_names_and_words_the_dictionary_lacks() -> None:
    marked = stressify(
        "Її звати Цірі. Кого шукає Ґеральт у Даймонд-сіті? Жахоморфи на Акілі.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    for word in ("Її́", "Ці́рі", "Кого́", "Ґе́ральт", "Да́ймонд-", "Жахомо́рфи", "Акі́лі"):
        assert word in marked, word


def test_sam_is_the_very_after_a_demonstrative_or_a_preposition() -> None:
    assert _reaccent_context_homonyms("Вона сама це знає.") == "Вона сама́ це знає."
    assert _reaccent_context_homonyms("Та сама людина.") == "Та са́ма людина."
    assert _reaccent_context_homonyms("З таким самим успіхом.") == "З таким са́мим успіхом."
    assert _reaccent_context_homonyms("До самого кінця.") == "До са́мого кінця."
    assert _reaccent_context_homonyms("Його самого не було.") == "Його самого́ не було.".replace(
        "самого́", "само́го"
    )
    # «Для самого себе»: by oneself, whatever the preposition.
    assert _reaccent_context_homonyms("Для самого себе.") == "Для само́го себе."


def test_proshu_boiu_zaklad_follow_the_words_around_them() -> None:
    assert _reaccent_context_homonyms("Прошу, сідайте.") == "Про́шу, сідайте."
    assert _reaccent_context_homonyms("Я вас прошу.") == "Я вас прошу́."
    assert _reaccent_context_homonyms("Прошу тебе, не треба.") == "Прошу́ тебе, не треба."
    assert _reaccent_context_homonyms("У бою все інакше. До бою!") == "У бою́ все інакше. До бо́ю!"
    assert _reaccent_context_homonyms("Б'юся об заклад.") == "Б'юся об закла́д."
    assert _reaccent_context_homonyms("Цей заклад зачинено.") == "Цей заклад зачинено."


def test_stressify_reads_the_defaults_table_from_the_config() -> None:
    config = StressConfig(
        enabled=True,
        lexicon_path="",
        defaults_path=str(_DEFAULTS),
        disambiguation="dictionary",
    )
    assert stressify("Дякую.", config) == "Дя́кую."
    assert StressConfig().defaults_path == "configs/stress_defaults.txt"


def test_imperative_is_not_read_as_a_noun() -> None:
    marked = stressify(
        "Говори прямо. Лови гранату! Ходи сюди.",
        StressConfig(enabled=True, lexicon_path=str(_LEXICON), disambiguation="dictionary"),
    )
    for word in ("Говори́", "Лови́", "Ходи́"):
        assert word in marked, word

    r = _reaccent_context_homonyms
    assert r("Поклади на стіл.") == "Поклади́ на стіл."
    assert r("Величезні поклади мінералів.") == "Величезні по́клади мінералів."
    assert r("Плати або йди. Без плати не піду.") == "Плати́ або йди. Без пла́ти не піду."
    assert r("Гідної плати.") == "Гідної пла́ти."
    assert r("Спали це місце.") == "Спали́ це місце."
    assert r("Ми спали.") == "Ми спали."
    assert r("Назви хоч одну причину. Без назви.") == "Назви́ хоч одну причину. Без на́зви."
    assert r("Поділися зі мною.") == "Поділи́ся зі мною."
    assert r("Куди вони поділися?") == "Куди вони поділися?"


def test_vody_dushi_prava_robotamy_khana_follow_the_words_around_them() -> None:
    r = _reaccent_context_homonyms
    assert r("Трохи води? Стічні води.") == "Трохи води́? Стічні во́ди."
    assert r("Ані душі.") == "Ані душі́."
    assert r("Не маєте права тут бути.") == "Не маєте пра́ва тут бути."
    assert r("Права рука.") == "Пра́ва рука."
    assert r("Хто дав тобі права трощити?") == "Хто дав тобі пра́ва трощити?"
    assert r("Свої права.") == "Свої права."
    assert r("Воюють з роботами. Над роботами.") == "Воюють з ро́ботами. Над робо́тами."
    assert r("Тобі хана! За великого хана!") == "Тобі хана́! За великого ха́на!"


def test_profanity_is_stressed_from_the_lexicon() -> None:
    lexicon = _load_lexicon(str(_LEXICON))
    for marked in (
        "по́хуй",
        "на́хуй",
        "по́хер",
        "нахуя́",
        "ніхуя́",
        "хуйня́",
        "пизде́ць",
        "їба́ний",
        "йо́баний",
        "ви́їбав",
        "заїба́ло",
        "від'їби́ся",
        "довбойо́б",
        "пі́дар",
        "муда́к",
        "мудака́",
        "су́ки",
        "су́чка",
        "ку́рва",
        "сра́на",
        "засра́нець",
        "обісра́вся",
        "насця́в",
        "гівню́к",
        "приду́рки",
        "ви́блядок",
        "на́волоче",
        "охує́нний",
        "чорто́вськи",
    ):
        plain = strip_stress_marks(marked)
        assert apply_lexicon(plain, lexicon) == marked
        assert apply_lexicon(plain.capitalize(), lexicon) == marked.capitalize()
    # Whatever the dictionary put there, the lexicon wins.
    assert apply_lexicon("поху́й", lexicon) == "по́хуй"


def test_khuia_khera_khrina_after_ni_and_do() -> None:
    r = _reaccent_context_homonyms
    assert r("Якого хуя ти тут робиш?") == "Якого ху́я ти тут робиш?"
    assert r("Ні хуя собі!") == "Ні хуя́ собі!"
    assert r("Там до хуя роботи.") == "Там до хуя́ роботи."
    assert r("Якого хера? Ні хера не видно.") == "Якого хе́ра? Ні хера́ не видно."
    assert r("Якого хріна? Ні хріна собі.") == "Якого хрі́на? Ні хріна́ собі."
    assert r("Завали пельку!") == "Завали́ пельку!"
    assert r("Чортів син! До чортів!") == "Чо́ртів син! До чорті́в!"
    assert r("Цей бісів парк. Пилових бісів і досі повно.") == (
        "Цей бі́сів парк. Пилових бісі́в і досі повно."
    )


def test_yaka_after_the_word_yak_is_the_pronoun() -> None:
    # «як» is nearly always the conjunction; only the animal's own things point to the yak.
    kept = "Он як? Яка́ великодушність. Як яка́ халепа."
    assert _reaccent_context_homonyms(kept) == kept
    assert _reaccent_context_homonyms("Роги яка стирчать.") == "Роги я́ка стирчать."


def test_a_noun_after_two_to_four_takes_the_genitive_singular_stress() -> None:
    assert _reaccent_context_homonyms("Минуло два місяці́.") == "Минуло два мі́сяці."
    assert _reaccent_context_homonyms("Три поля́ й чотири крила.") == "Три по́ля й чотири крила́."
    assert _reaccent_context_homonyms("Обидва брати́ тут.") == "Обидва бра́ти тут."
    # One word agreeing with the noun may stand between them.
    assert _reaccent_context_homonyms("три зламані ре́бра") == "три зламані ребра́"
    # The numeral's gender picks the noun: «пта́шка» the bird, «шмато́чок» the piece.
    assert _reaccent_context_homonyms("дві пташки́") == "дві пта́шки"
    assert _reaccent_context_homonyms("два шмато́чки") == "два шмато́чки"
    # Without a numeral, or with a verb after a noun, nothing changes.
    assert _reaccent_context_homonyms("Ці місяці́ минули.") == "Ці місяці́ минули."
    assert _reaccent_context_homonyms("Два ти́жні жили́.") == "Два ти́жні жили́."
    # Where the dictionary has no second reading of the spelling, the word is left alone.
    assert _reaccent_context_homonyms("два сини́") == "два сини́"


def test_sam_agrees_with_its_demonstrative_and_reads_an_extremity_after_it() -> None:
    assert _reaccent_context_homonyms("Я та сама дівчина.") == "Я та са́ма дівчина."
    # «це» is the object here, not a word agreeing with «сама».
    assert _reaccent_context_homonyms("Зроблю це сама.") == "Зроблю це сама́."
    assert _reaccent_context_homonyms("Це сама вершина гри.") == "Це са́ма вершина гри."
    assert _reaccent_context_homonyms("Це підточує самі основи.") == "Це підточує са́мі основи."


def test_a_verb_form_is_told_from_a_noun_or_an_adjective_by_its_neighbours() -> None:
    cases = {
        "Не вини себе.": "Не вини́ себе.",
        "Я вдала, що співчуваю.": "Я вдала́, що співчуваю.",
        "Вдала вилазка.": "Вда́ла вилазка.",
        "Пощади нас!": "Пощади́ нас!",
        "Без пощади!": "Без поща́ди!",
        "Пощади не буде.": "Поща́ди не буде.",
        "Іди твори історію.": "Іди твори́ історію.",
        "Я читав його твори.": "Я читав його тво́ри.",
        "Ловлю сигнал.": "Ловлю́ сигнал.",
        "Посади мене за гашетку.": "Посади́ мене за гашетку.",
        "Я просто втечу.": "Я просто втечу́.",
        "Щойно доросла до школи.": "Щойно доросла́ до школи.",
        "Вона вже доросла.": "Вона вже доро́сла.",
        "Що не назви, усе є.": "Що не назви́, усе є.",
        "Розкладу тобі все.": "Розкладу́ тобі все.",
    }
    for plain, marked in cases.items():
        assert _reaccent_context_homonyms(plain) == marked, plain


def test_the_case_the_words_before_require_picks_the_reading() -> None:
    cases = {
        # Only the genitive follows these, and the genitive plural is spelled otherwise.
        "Без брехні!": "Без брехні́!",
        "Не буде війни.": "Не буде війни́.",
        "Трохи руди.": "Трохи руди́.",
        "Біля замку.": "Біля за́мку.",
        # The locative, for a spelling that cannot be an accusative.
        "У роду не було.": "У роду́ не було.",
        "У нашому роду.": "У нашому роду́.",
        "На краю.": "На краю́.",
    }
    for plain, marked in cases.items():
        assert _reaccent_context_homonyms(plain) == marked, plain
    # Left alone: an accusative is possible («на плечі»), the spelling is two nouns of different
    # genders («шматки»), or the word is not a noun in every reading («до яку»).
    for kept in ("На плечі.", "До шматки.", "Трохи велику."):
        assert _reaccent_context_homonyms(kept) == kept, kept


def test_single_words_the_review_found_read_the_other_way() -> None:
    cases = {
        "Бігом!": "Біго́м!",
        "Займатися бігом.": "Займатися бі́гом.",
        "Налий по вінця.": "Налий по ві́нця.",
        "Тримай у теплі, у безпеці.": "Тримай у теплі́, у безпеці.",
        "Тікати в теплі краї.": "Тікати в теплі краї.",
        "На людському горі.": "На людському го́рі.",
        "Сморід гнилі.": "Сморід гни́лі.",
        "Лише на свята.": "Лише на свята́.",
        "Поверх за поверхом.": "По́верх за поверхом.",
        "Взято до відома.": "Взято до ві́дома.",
        "Це не до добра.": "Це не до добра́.",
        "Битва добра і зла.": "Битва добра́ і зла.",
        "Стояла за барною стійкою.": "Стояла за барною сті́йкою.",
    }
    for plain, marked in cases.items():
        assert _reaccent_context_homonyms(plain) == marked, plain
