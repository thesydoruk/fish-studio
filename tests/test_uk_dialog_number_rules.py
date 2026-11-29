"""Coverage checks for corpus-derived Ukrainian dialogue number rules."""

from __future__ import annotations

from fish_studio.textnorm.uk_dialog_number_rules import (
    classify_number_spans,
    iter_number_rules,
)


def test_rule_ids_are_unique() -> None:
    ids = [rule.id for rule in iter_number_rules()]
    assert len(ids) == len(set(ids))


def test_priority_vault_not_year() -> None:
    hits = classify_number_spans("Чули про Сховище 81?")
    assert [rule.id for rule, _ in hits] == ["vault_id"]


def test_priority_caps_not_year() -> None:
    hits = classify_number_spans("Мені потрібно 2000 кришок.")
    assert [rule.id for rule, _ in hits] == ["caps_amount"]


def test_date_and_time() -> None:
    hits = classify_number_spans("Запис номер три, 26 лютого 2077 року. Час... 12:35.")
    ids = [rule.id for rule, _ in hits]
    assert "date_day_month_year" in ids
    assert "time_hhmm" in ids


def test_phone_and_dotted_clock() -> None:
    ids = [
        rule.id for rule, _ in classify_number_spans("за номером 005-02-55-211. з 09.00 до 18.00.")
    ]
    assert ids == ["phone_hyphen", "time_hhmm_dot", "time_hhmm_dot"]


def test_year_locative() -> None:
    hits = classify_number_spans("Битви - це так у 2077-му.")
    assert hits[0][0].id == "year_with_roku"


def test_alnum_codename_is_one_span() -> None:
    hits = classify_number_spans("Ви ставите під сумнів мої накази, X6?")
    assert len(hits) == 1
    assert hits[0][0].id == "alnum_codename"
    ids = [rule.id for rule, _ in classify_number_spans("H2-22 і модель RC7024")]
    assert ids == ["alnum_codename", "alnum_codename"]


def test_percent_and_countdown() -> None:
    assert classify_number_spans("Довірчий інтервал... 2,74%.")[0][0].id == "percent"
    ids = [rule.id for rule, _ in classify_number_spans("5... 4... 3... 2... 1...")]
    assert ids == ["countdown"] * 5


def test_deal_split() -> None:
    hits = classify_number_spans("70 на 30 і цуценя.")
    assert [rule.id for rule, _ in hits] == ["deal_split"]


def test_examples_on_each_rule_match_themselves() -> None:
    """Every documented example must trigger its owning rule at least once."""
    for rule in iter_number_rules():
        matched_any = False
        for example in rule.examples:
            if not any(ch.isdigit() for ch in example):
                continue
            ids = {hit.id for hit, _ in classify_number_spans(example)}
            if rule.id in ids:
                matched_any = True
                break
        assert matched_any, f"rule {rule.id} examples did not self-match"


def test_year_of_any_century_before_its_noun() -> None:
    hits = classify_number_spans("втекли до Квінсі у 2285 році.")
    assert [rule.id for rule, _ in hits] == ["year_with_roku"]
    hits = classify_number_spans("Я був у Ривії 1268 року.")
    assert [rule.id for rule, _ in hits] == ["year_with_roku"]


def test_year_rule_stays_out_of_counts() -> None:
    assert [rule.id for rule, _ in classify_number_spans("82000 років")] == ["bare_thousands_plus"]
    assert [rule.id for rule, _ in classify_number_spans("2000 років тому")] == ["duration_unit"]
    assert [rule.id for rule, _ in classify_number_spans("у 1950-х роках")] == ["year_with_roku"]


def test_short_year_century_and_range() -> None:
    assert classify_number_spans("У '26 році")[0][0].id == "short_year"
    assert classify_number_spans("у 17 столітті")[0][0].id == "century"
    assert classify_number_spans("Тут 1245–1254 роки...")[0][0].id == "year_range"


def test_day_and_month_without_a_year_is_a_date() -> None:
    assert classify_number_spans("повернувся 14 травня")[0][0].id == "date_day_month"
    ids = [rule.id for rule, _ in classify_number_spans("з 23 жовтня 2077 року")]
    assert ids == ["date_day_month_year"]


def test_hours_and_ordinals_before_a_noun() -> None:
    assert classify_number_spans("з 0600 до 1800")[0][0].id == "military_hours"
    assert classify_number_spans("на 8 поверсі")[0][0].id == "ordinal_before_noun"
    assert classify_number_spans("8 поверхів")[0][0].id == "bare_int"


def test_compounds_and_hanging_halves() -> None:
    assert classify_number_spans("200-річним досвідом")[0][0].id == "digit_compound"
    assert classify_number_spans("по 5-ту")[0][0].id == "hyphen_ordinal"
    ids = [rule.id for rule, _ in classify_number_spans("для 2-, 3- і 12-гранного")]
    assert ids == ["hanging_compound", "hanging_compound", "digit_compound"]


def test_abbreviated_unit_has_its_own_rule() -> None:
    assert classify_number_spans("формати: 2 мм")[0][0].id == "metric_unit"
    assert classify_number_spans("зі швидкістю 35 км/год")[0][0].id == "metric_unit"
    assert classify_number_spans("за 10 км")[0][0].id == "distance_unit"


def test_calibre_power_and_numbered_issue() -> None:
    assert classify_number_spans("під патрон .45 ACP")[0][0].id == "leading_dot"
    assert classify_number_spans("знайдено 3^20 пунктів")[0][0].id == "power"
    assert [rule.id for rule, _ in classify_number_spans("випуск №12...")] == ["hash_id"]


def test_codes_have_their_own_rules() -> None:
    assert classify_number_spans("Код авторизації Зета-5-3-Кіло")[0][0].id == "word_chain"
    assert classify_number_spans("Код 0-0-1.")[0][0].id == "phone_hyphen"
    assert classify_number_spans("Агент 006")[0][0].id == "leading_zero"
    assert classify_number_spans("Введіть код доступу 9003.")[0][0].id == "code_word_number"
