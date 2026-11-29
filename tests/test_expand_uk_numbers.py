"""Ukrainian dialogue number expansion for TTS."""

from __future__ import annotations

import pytest

from fish_studio.textnorm.expand_uk_numbers import expand_uk_numbers, should_expand_numbers
from fish_studio.textnorm.uk_numwords import (
    cardinal,
    compound_prefix,
    decimal_words,
    half_words,
    ordinal,
    year_words,
)


def test_should_expand_only_uk() -> None:
    assert should_expand_numbers("uk")
    assert should_expand_numbers("uk-UA")
    assert should_expand_numbers(None)
    assert not should_expand_numbers("en")
    assert not should_expand_numbers("zh")


def test_cardinals() -> None:
    assert cardinal(0) == "нуль"
    assert cardinal(81) == "вісімдесят один"
    assert cardinal(111) == "сто одинадцять"
    assert cardinal(2000) == "дві тисячі"
    assert cardinal(2, gender="fem") == "дві"


def test_vault_and_caps() -> None:
    assert expand_uk_numbers("Чули про Сховище 81?") == "Чули про Сховище вісімдесят один?"
    assert expand_uk_numbers("Мені потрібно 2000 кришок.") == "Мені потрібно дві тисячі кришок."


def test_date_and_year() -> None:
    out = expand_uk_numbers("22 жовтня 2077 року")
    assert "жовтня" in out
    assert "року" in out
    assert not any(ch.isdigit() for ch in out)

    assert "2077" not in expand_uk_numbers("Битви - це так у 2077-му.")
    assert year_words(2077, case="loc").endswith("ому")


def test_time_percent_countdown() -> None:
    assert expand_uk_numbers("Шоу починається рівно о 21:00.") == (
        "Шоу починається рівно о двадцять першій нуль нуль."
    )
    assert expand_uk_numbers("Час... 12:35.") == "Час... дванадцята тридцять п'ять."
    assert expand_uk_numbers("35% алкоголю.") == "тридцять п'ять відсотків алкоголю."
    assert expand_uk_numbers("5... 4... 3...") == "п'ять... чотири... три..."


def test_decimal_and_half_words() -> None:
    assert decimal_words(2, "74") == "дві цілих сімдесят чотири сотих"
    assert decimal_words(135, "2") == "сто тридцять п'ять цілих дві десятих"
    assert decimal_words(0, "0013") == "нуль цілих тринадцять десятитисячних"
    assert decimal_words(21, "1") == "двадцять одна ціла одна десята"
    assert half_words(3) == "три з половиною"
    assert half_words(1) == "півтора"
    assert half_words(1, gender="fem") == "півтори"


def test_temperature_decimals() -> None:
    assert expand_uk_numbers("Ідеальна температура - 135.5 градусів за фаренгейтом") == (
        "Ідеальна температура - сто тридцять п'ять з половиною градусів за фаренгейтом"
    )
    assert expand_uk_numbers("Ідеальна температура - 135.2 градусів за фаренгейтом") == (
        "Ідеальна температура - сто тридцять п'ять цілих дві десятих градуса за фаренгейтом"
    )
    assert expand_uk_numbers("Ваша кава. 173,5 градуса за Фаренгейтом.") == (
        "Ваша кава. сто сімдесят три з половиною градуси за Фаренгейтом."
    )
    assert expand_uk_numbers("температурою до 56 градусів") == (
        "температурою до п'ятдесяти шести градусів"
    )
    assert expand_uk_numbers("надворі -2 градуси") == "надворі мінус два градуси"


def test_percent_decimals_and_agreement() -> None:
    assert expand_uk_numbers("Довірчий інтервал... 2,74%.") == (
        "Довірчий інтервал... дві цілих сімдесят чотири сотих відсотка."
    )
    assert expand_uk_numbers("на 0,04 відсотка") == "на нуль цілих чотири сотих відсотка"
    assert expand_uk_numbers("ймовірність 95,23 відсотка") == (
        "ймовірність дев'яносто п'ять цілих двадцять три сотих відсотка"
    )
    assert expand_uk_numbers("Резервна енергія: 34%.") == (
        "Резервна енергія: тридцять чотири відсотки."
    )
    assert expand_uk_numbers("41%") == "сорок один відсоток"
    assert expand_uk_numbers("на 100% сумісні") == "на сто відсотків сумісні"


def test_duration_and_bare_decimals() -> None:
    assert expand_uk_numbers("Кричали 5,02 секунди.") == ("Кричали п'ять цілих дві сотих секунди.")
    assert expand_uk_numbers("будуть готові за 13.2 години") == (
        "будуть готові за тринадцять цілих дві десятих години"
    )
    assert expand_uk_numbers("у 3,5 раза точніша") == "у три з половиною раза точніша"
    assert expand_uk_numbers("2 години ночі") == "дві години ночі"
    assert expand_uk_numbers("відстань 1.5 км") == "відстань півтора кілометра"


def test_versions_stay_spoken_digits() -> None:
    assert expand_uk_numbers("людина моделі 1.0") == "людина моделі один нуль"
    assert expand_uk_numbers("пару коробок 5.56") == "пару коробок п'ять п'ятдесят шість"


def test_dotted_clock_takes_case_from_preposition() -> None:
    assert expand_uk_numbers("Години роботи: з 09.00 до 18.00.") == (
        "Години роботи: з дев'ятої нуль нуль до вісімнадцятої нуль нуль."
    )
    assert expand_uk_numbers("з 9.00") == "з дев'ятої нуль нуль"
    assert expand_uk_numbers("о 09.00") == "о дев'ятій нуль нуль"


def test_dotted_decimal_with_unit_is_not_a_clock() -> None:
    assert expand_uk_numbers("до 12.50 відсотка") == "до дванадцять цілих п'ятдесят сотих відсотка"
    assert expand_uk_numbers("з 13.2 години") == "з тринадцять цілих дві десятих години"
    assert expand_uk_numbers("відстань 1.5 км") == "відстань півтора кілометра"


def test_hyphenated_phone_keeps_leading_zeros() -> None:
    assert expand_uk_numbers("Телефонуйте за номером 005-02-55-211") == (
        "Телефонуйте за номером нуль нуль п'ять, нуль два, п'ять п'ять, два один один"
    )
    # Two-group ranges without a leading zero stay ranges.
    assert expand_uk_numbers("10-15") == "десять — п'ятнадцять"
    assert expand_uk_numbers("2077-2078") == "дві тисячі сімдесят сім — дві тисячі сімдесят вісім"


def test_library_notice_line() -> None:
    out = expand_uk_numbers(
        "Якщо картка загубилася, будь ласка, поверніть її до бібліотеки. "
        "Телефонуйте за номером 005-02-55-211 або завітайте до нас за адресою: "
        "вулиця Мерое, 78, Джемрок. Години роботи: з 09.00 до 18.00."
    )
    assert not any(ch.isdigit() for ch in out)
    assert "нуль нуль п'ять, нуль два, п'ять п'ять, два один один" in out
    assert "вулиця Мерое, сімдесят вісім, Джемрок" in out
    assert "з дев'ятої нуль нуль до вісімнадцятої нуль нуль" in out


def test_designation_is_read_letter_by_letter() -> None:
    assert expand_uk_numbers("Накази для X6.") == "Накази для ікс шість."
    assert expand_uk_numbers("Розмовляє з X6-88.") == "Розмовляє з ікс шість вісімдесят вісім."
    assert expand_uk_numbers("H2-22 у безпеці.") == "аш два двадцять два у безпеці."
    assert expand_uk_numbers("складається з CO2.") == "складається з це о два."
    assert expand_uk_numbers("броню T-60.") == "броню те шістдесят."
    assert expand_uk_numbers("SY-920 — постійна зупинка") == (
        "ес ігрек дев'ятсот двадцять — постійна зупинка"
    )
    assert expand_uk_numbers("Пішак на d4...") == "Пішак на де чотири..."
    # Ukrainian letters have names too.
    assert expand_uk_numbers("дозвіл А38 обов'язковий") == "дозвіл а тридцять вісім обов'язковий"
    assert expand_uk_numbers("надійність, як АК-47.") == "надійність, як а ка сорок сім."


def test_deal_and_ratio() -> None:
    assert expand_uk_numbers("70 на 30 і цуценя.") == "сімдесят на тридцять і цуценя."
    assert "двадцять чотири на сім" in expand_uk_numbers("на зв'язку 24/7")


def test_radio_hour() -> None:
    assert expand_uk_numbers("11 година ранку.") == "одинадцята година ранку."


def test_hash_and_bare() -> None:
    assert expand_uk_numbers("Реактор №3 несправний.") == "Реактор номер три несправний."
    assert expand_uk_numbers("150.") == "сто п'ятдесят."


def test_ordinal_day() -> None:
    assert ordinal(22, gender="neut", case="nom") == "двадцять друге"
    assert ordinal(1, gender="fem", case="nom") == "перша"


def test_hyphen_ordinals() -> None:
    assert expand_uk_numbers("15-го") == "п'ятнадцятого"
    assert expand_uk_numbers("15го") == "п'ятнадцятого"
    assert expand_uk_numbers("15‑го") == "п'ятнадцятого"  # U+2011
    assert expand_uk_numbers("з 15-го числа") == "з п'ятнадцятого числа"
    assert expand_uk_numbers("1-го") == "першого"
    assert expand_uk_numbers("2-го") == "другого"
    assert expand_uk_numbers("3-го") == "третього"
    assert expand_uk_numbers("21-го") == "двадцять першого"
    assert expand_uk_numbers("15-й") == "п'ятнадцятий"
    assert expand_uk_numbers("15й") == "п'ятнадцятий"
    assert expand_uk_numbers("на 15-му рівні") == "на п'ятнадцятому рівні"
    assert expand_uk_numbers("2-ге") == "друге"
    assert expand_uk_numbers("7-ма") == "сьома"
    assert expand_uk_numbers("1ша") == "перша"
    assert expand_uk_numbers("15-ої") == "п'ятнадцятої"
    assert expand_uk_numbers("15-ій") == "п'ятнадцятій"
    assert expand_uk_numbers("2-х") == "двох"
    assert expand_uk_numbers("15-ти") == "п'ятнадцяти"
    assert expand_uk_numbers("15th") == "п'ятнадцятий"
    assert expand_uk_numbers("10-15") == "десять — п'ятнадцять"
    # Designations are read out; years keep their rules.
    assert expand_uk_numbers("X6") == "ікс шість"
    assert expand_uk_numbers("1R") == "один ер"
    assert "2077" not in expand_uk_numbers("у 2077-му")
    assert expand_uk_numbers("у 2077-му").endswith("ому")
    assert "1980" not in expand_uk_numbers("1980-х")


def test_round_thousand_is_one_ordinal_word() -> None:
    assert ordinal(1000) == "тисячний"
    assert ordinal(2000, gender="fem") == "двотисячна"
    assert expand_uk_numbers("У 2000 році все почалося.") == "У двотисячному році все почалося."
    assert expand_uk_numbers("до 2000 року") == "до двотисячного року"


def test_year_of_any_century_takes_the_case_of_its_noun() -> None:
    # The year rules knew only 19xx and 20xx; the games are set in 22xx, 23xx and 12xx.
    assert (
        expand_uk_numbers("втекли до Квінсі у 2285 році.")
        == "втекли до Квінсі у дві тисячі двісті вісімдесят п'ятому році."
    )
    assert expand_uk_numbers("до 2200 року") == "до дві тисячі двохсотого року"
    assert (
        expand_uk_numbers("Я був у Ривії 1268 року.")
        == "Я був у Ривії тисяча двісті шістдесят восьмого року."
    )
    assert expand_uk_numbers("за 2077 рік.") == "за дві тисячі сімдесят сьомий рік."
    assert expand_uk_numbers("Пам'ятаєш 964 рік?") == "Пам'ятаєш дев'ятсот шістдесят четвертий рік?"


def test_a_count_of_years_is_not_a_year() -> None:
    assert expand_uk_numbers("близько 2000 років тому") == "близько двох тисяч років тому"
    assert expand_uk_numbers("Минув 101 рік.") == "Минув сто один рік."
    assert expand_uk_numbers("21 рік тому") == "двадцять один рік тому"


def test_year_pattern_stays_out_of_larger_numbers() -> None:
    # «82 000» is joined to 82000 first; the year rule then matched its tail.
    assert expand_uk_numbers("за всі 82 000 років") == "за всі вісімдесят дві тисячі років"
    assert expand_uk_numbers("нагороду у 200 000 кришок") == "нагороду у двісті тисяч кришок"


def test_number_after_a_preposition_needs_its_noun_to_be_a_year() -> None:
    # Store numbers and counts follow «в» too; only «році», a suffix or the end
    # of the phrase makes it a year.
    assert "вісімнадцять немає" in expand_uk_numbers("Хіба в 1518 немає посібника?")
    assert expand_uk_numbers("Це було у 2077.") == "Це було у дві тисячі сімдесят сьомому."


def test_decades() -> None:
    assert expand_uk_numbers("у 1950-х роках") == "у тисяча дев'ятсот п'ятдесятих роках"
    assert expand_uk_numbers("ще у 2100-х.") == "ще у дві тисячі сотих."


def test_year_abbreviation_reads_as_the_noun() -> None:
    assert (
        expand_uk_numbers("Дата: 15 березня 2275 р. Копія: штаб.")
        == "Дата: п'ятнадцяте березня дві тисячі двісті сімдесят п'ятого року. Копія: штаб."
    )
    assert (
        expand_uk_numbers("у 2077 р. він поїхав") == "у дві тисячі сімдесят сьомому році він поїхав"
    )
    assert (
        expand_uk_numbers("з 1845 р. живе тут") == "з тисяча вісімсот сорок п'ятого року живе тут"
    )


def test_date_with_a_year_of_any_century() -> None:
    assert (
        expand_uk_numbers("27 вересня 2140 року")
        == "двадцять сьоме вересня дві тисячі сто сорокового року"
    )


def test_year_range() -> None:
    assert (
        expand_uk_numbers("Тут 1245–1254 роки...")
        == "Тут тисяча двісті сорок п'ятий — тисяча двісті п'ятдесят четвертий роки..."
    )
    assert expand_uk_numbers("Вина врожаїв 1255–1264 років...") == (
        "Вина врожаїв тисяча двісті п'ятдесят п'ятого — тисяча двісті шістдесят четвертого років..."
    )


def test_century_takes_the_case_of_its_noun() -> None:
    assert expand_uk_numbers("у 17 столітті") == "у сімнадцятому столітті"
    assert expand_uk_numbers("доріс до 24 століття.") == "доріс до двадцять четвертого століття."
    assert expand_uk_numbers("перетягнув їх у 24 століття.") == (
        "перетягнув їх у двадцять четверте століття."
    )
    assert expand_uk_numbers('переклад "Бгагавад-гіти" 18 століття') == (
        'переклад "Бгагавад-гіти" вісімнадцятого століття'
    )
    assert expand_uk_numbers("17 століття було жорстоким") == "сімнадцяте століття було жорстоким"


def test_short_year_is_an_ordinal_without_the_apostrophe() -> None:
    assert expand_uk_numbers("У '26 році вона") == "У двадцять шостому році вона"
    assert expand_uk_numbers("тривали з '27 по '29 рік") == (
        "тривали з двадцять сьомого по двадцять дев'ятий рік"
    )
    assert expand_uk_numbers("під час висадки у '08.") == "під час висадки у восьмому."
    assert expand_uk_numbers("дійсна до липня '53.") == "дійсна до липня п'ятдесят третього."
    assert expand_uk_numbers("Юна Міс Оранж '37.") == "Юна Міс Оранж тридцять сьомого."
    assert expand_uk_numbers("було написано '43.") == "було написано сорок третій."
    assert expand_uk_numbers("висадилася у '08-му.") == "висадилася у восьмому."
    assert expand_uk_numbers("Зараз '51-й, і весна") == "Зараз п'ятдесят перший, і весна"


def test_apostrophe_that_opens_a_quote_is_not_a_short_year() -> None:
    assert expand_uk_numbers("На них написано '20'.") == "На них написано 'двадцять'."
    assert expand_uk_numbers("завдовжки '19 кроків") == "завдовжки 'дев'ятнадцять кроків"
    assert expand_uk_numbers("'50/50'") == "'п'ятдесят на п'ятдесят'"
    assert expand_uk_numbers("називають '41-м' -- за") == "називають 'сорок першим' -- за"


def test_bare_year_closes_its_phrase() -> None:
    assert (
        expand_uk_numbers('у голозаписі "Менеджер міста 2078".')
        == 'у голозаписі "Менеджер міста дві тисячі сімдесят восьмий".'
    )
    # A word after the number means it counts something.
    assert "тридцяти семи симульованих" in expand_uk_numbers("у 1872 з 1937 симульованих боїв")


def test_full_date_says_when_unless_it_names_the_day() -> None:
    year = "дві тисячі сімдесят сьомого року"
    # A date on its own, after a colon or a dash, or after «на» names the day.
    assert expand_uk_numbers("22 жовтня 2077 року.") == f"двадцять друге жовтня {year}."
    assert expand_uk_numbers("Дата звіту — 14 липня 2077 року.") == (
        f"Дата звіту — чотирнадцяте липня {year}."
    )
    assert expand_uk_numbers("запланована на 1 січня 2078 року.") == (
        "запланована на перше січня дві тисячі сімдесят восьмого року."
    )
    # Anywhere else it answers «коли?».
    assert expand_uk_numbers("з 23 жовтня 2077 року.") == f"з двадцять третього жовтня {year}."
    assert expand_uk_numbers("23 жовтня 2077 року вона була в епіцентрі.") == (
        f"двадцять третього жовтня {year} вона була в епіцентрі."
    )


def test_day_and_month_without_a_year() -> None:
    assert expand_uk_numbers("Коли я повернувся сюди 14 травня, Комуна вже впала.") == (
        "Коли я повернувся сюди чотирнадцятого травня, Комуна вже впала."
    )
    assert expand_uk_numbers("Минулої суботи, 23 жовтня, дорогою") == (
        "Минулої суботи, двадцять третього жовтня, дорогою"
    )
    assert expand_uk_numbers("Це ніч 4 березня, і") == "Це ніч четвертого березня, і"
    assert expand_uk_numbers("'М' згадується 9 і 15 березня.") == (
        "'М' згадується дев'ятого і п'ятнадцятого березня."
    )


def test_day_and_month_that_name_the_day() -> None:
    assert (
        expand_uk_numbers("Ми орієнтуємося на 4 березня.") == "Ми орієнтуємося на четверте березня."
    )
    assert expand_uk_numbers("мій день народження — 11 червня!") == (
        "мій день народження — одинадцяте червня!"
    )
    assert expand_uk_numbers("він сьогодні, 11 червня!") == "він сьогодні, одинадцяте червня!"
    assert expand_uk_numbers("Але щойно настає 1 січня") == "Але щойно настає перше січня"
    assert expand_uk_numbers("23 жовтня.") == "двадцять третє жовтня."


def test_abbreviated_month_before_a_short_year() -> None:
    assert expand_uk_numbers("\"6 ЛЮТ, '51: Трохи") == "\"шостого лютого, п'ятдесят першого: Трохи"
    # Without the year the capitals may be a word of their own.
    assert expand_uk_numbers("5 ЛИСТ НА СТОЛІ") == "п'ять ЛИСТ НА СТОЛІ"


def test_a_number_before_a_month_that_is_no_day() -> None:
    assert expand_uk_numbers("40 травня") == "сорок травня"


def test_cardinal_declines_through_all_six_cases() -> None:
    assert [cardinal(5, case=case) for case in ("nom", "gen", "dat", "acc", "ins", "loc")] == [
        "п'ять",
        "п'яти",
        "п'яти",
        "п'ять",
        "п'ятьма",
        "п'яти",
    ]
    assert cardinal(40, case="gen") == "сорока"
    assert cardinal(90, case="ins") == "дев'яноста"
    assert cardinal(250, case="gen") == "двохсот п'ятдесяти"
    assert cardinal(437, case="ins") == "чотирмастами тридцятьма сьома"
    assert cardinal(21, gender="fem", case="acc") == "двадцять одну"
    assert cardinal(2, gender="fem") == "дві"


def test_thousand_is_a_noun_of_its_own() -> None:
    # «тисяча кришок», not «одна тисяча кришок»; and it declines.
    assert cardinal(1000) == "тисяча"
    assert cardinal(1500, case="acc") == "тисячу п'ятсот"
    assert cardinal(1000, case="gen") == "тисячі"
    assert cardinal(2000, case="gen") == "двох тисяч"
    assert cardinal(5000, case="ins") == "п'ятьма тисячами"
    assert cardinal(21000) == "двадцять одна тисяча"
    assert cardinal(72000, case="gen") == "сімдесяти двох тисяч"
    assert cardinal(2_500_000, case="gen") == "двох мільйонів п'ятисот тисяч"


def test_cardinal_takes_the_case_of_its_preposition() -> None:
    assert expand_uk_numbers("дітям до 5 років") == "дітям до п'яти років"
    assert expand_uk_numbers("Як щодо 250 кришок?") == "Як щодо двохсот п'ятдесяти кришок?"
    assert expand_uk_numbers("менш ніж за 1000 кришок") == "менш ніж за тисячу кришок"
    assert expand_uk_numbers("після 200 років заморозки") == "після двохсот років заморозки"
    assert expand_uk_numbers("менше 5 відсотків") == "менше п'яти відсотків"
    assert expand_uk_numbers("протягом 6 місяців") == "протягом шести місяців"
    assert expand_uk_numbers("знову підскочила до 2000.") == "знову підскочила до двох тисяч."
    # No preposition, no change.
    assert (
        expand_uk_numbers("Мені потрібно 250 кришок.") == "Мені потрібно двісті п'ятдесят кришок."
    )


def test_case_reaches_the_number_through_what_stands_between() -> None:
    assert expand_uk_numbers("близько 8 чи 9 років тому") == "близько восьми чи дев'яти років тому"
    assert expand_uk_numbers("від 12 до 40 місяців") == "від дванадцяти до сорока місяців"
    assert expand_uk_numbers("в межах десь 50 метрів") == "в межах десь п'ятдесяти метрів"
    assert expand_uk_numbers("одним із перших 14 племен") == "одним із перших чотирнадцяти племен"
    assert expand_uk_numbers("на всі 1000 відсотків") == "на всі тисячу відсотків"


def test_noun_after_the_number_shows_instrumental_and_locative() -> None:
    assert expand_uk_numbers("співбесіди з 30 людьми") == "співбесіди з тридцятьма людьми"
    assert expand_uk_numbers("інкрустовано 12 блакитними діамантами") == (
        "інкрустовано дванадцятьма блакитними діамантами"
    )
    assert expand_uk_numbers("в 9 випадках із 10") == "в дев'яти випадках із десяти"
    assert expand_uk_numbers("з 4") == "з чотирьох"
    assert expand_uk_numbers("із 1 чоловіком") == "із одним чоловіком"


def test_noun_makes_the_number_an_ordinal() -> None:
    assert expand_uk_numbers("квартиру на 8 поверсі?") == "квартиру на восьмому поверсі?"
    assert expand_uk_numbers("десь о 8 годині") == "десь о восьмій годині"
    assert expand_uk_numbers("стволи 44 калібру") == "стволи сорок четвертого калібру"
    assert expand_uk_numbers("8 поверхів") == "вісім поверхів"


def test_hour_before_morning_and_evening_follows_the_preposition() -> None:
    assert expand_uk_numbers("з 10 вечора до 6 ранку") == "з десятої вечора до шостої ранку"
    assert expand_uk_numbers("завтра о 8 ранку") == "завтра о восьмій ранку"
    assert expand_uk_numbers("Десь завжди вже 5 вечора") == "Десь завжди вже п'ята вечора"


def test_clock_time_after_more_prepositions() -> None:
    assert expand_uk_numbers("На 17:00 ще лишилося") == "На сімнадцяту нуль нуль ще лишилося"
    assert expand_uk_numbers("іде близько 22:00") == "іде близько двадцять другої нуль нуль"
    assert expand_uk_numbers("не раніше 21:00") == "не раніше двадцять першої нуль нуль"
    assert expand_uk_numbers("0:15") == "нульова п'ятнадцять"
    assert expand_uk_numbers("о 0:15") == "о нульовій п'ятнадцять"


def test_four_digit_hours_in_a_range() -> None:
    assert expand_uk_numbers("з 0600 до 1800 за місцевим часом") == (
        "з шостої нуль нуль до вісімнадцятої нуль нуль за місцевим часом"
    )


def test_gender_of_one_and_two_comes_from_the_noun() -> None:
    def tagged(**genders: str):
        return lambda text: {text.index(noun): gender for noun, gender in genders.items()}

    assert expand_uk_numbers(
        "Усього й треба - 2 дівчини й 1 чашка.", noun_genders=tagged(дівчини="fem", чашка="fem")
    ) == ("Усього й треба - дві дівчини й одна чашка.")
    assert expand_uk_numbers("розкрив 501 справу", noun_genders=tagged(справу="fem")) == (
        "розкрив п'ятсот одну справу"
    )
    assert expand_uk_numbers("на 1 запитання", noun_genders=tagged(запитання="neut")) == (
        "на одне запитання"
    )
    # Without a tagger, and for a noun it does not mark, the masculine stays.
    assert expand_uk_numbers("2 дівчини") == "два дівчини"
    assert expand_uk_numbers("2 кляпи", noun_genders=lambda text: {}) == "два кляпи"


def test_units_the_rules_know_need_no_tagger() -> None:
    assert expand_uk_numbers("2 кришки, 1 кришка, 21 кришка") == (
        "дві кришки, одна кришка, двадцять одна кришка"
    )
    assert expand_uk_numbers("з'явиться через 1 годину.") == "з'явиться через одну годину."
    assert expand_uk_numbers("стежать 31 годину на добу") == "стежать тридцять одну годину на добу"


def test_stanza_supplies_the_gender_when_text_is_prepared() -> None:
    pytest.importorskip("ukrainian_word_stress")
    stanza = pytest.importorskip("stanza")
    try:
        stanza.Pipeline(
            "uk",
            processors="tokenize,pos,mwt",
            download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
        )
    except Exception:
        pytest.skip("Ukrainian Stanza models are not available")
    from fish_studio.config import StressConfig
    from fish_studio.stress import strip_stress_marks
    from fish_studio.textnorm import prepare_synthesis_text

    config = StressConfig(enabled=True, lexicon_path="", disambiguation="stanza")
    prepared = prepare_synthesis_text(
        "Усього й треба - 2 дівчини й 1 чашка. А ще 2 роки.", language="uk", stress=config
    )
    assert (
        strip_stress_marks(prepared) == "Усього й треба - дві дівчини й одна чашка. А ще два роки."
    )


def test_more_ordinal_endings_after_a_number() -> None:
    assert expand_uk_numbers("з другої по 5-ту") == "з другої по п'яту"
    assert expand_uk_numbers("на 1-шу лінію") == "на першу лінію"
    assert (
        expand_uk_numbers('"69-ті" вийшли зі Сховища') == '"шістдесят дев\'яті" вийшли зі Сховища'
    )
    assert expand_uk_numbers("на дворі 2280-ті.") == "на дворі дві тисячі двісті вісімдесяті."
    assert expand_uk_numbers("між 50-ми і 70-ми") == "між п'ятдесятими і сімдесятими"
    assert expand_uk_numbers("з 5-ми людьми") == "з п'ятьма людьми"
    assert expand_uk_numbers("7-мого дня") == "сьомого дня"
    assert expand_uk_numbers("3-є місце") == "третє місце"


def test_ending_j_is_a_feminine_locative_before_a_noun_in_i() -> None:
    assert expand_uk_numbers("Бен уже на 7-й стадії") == "Бен уже на сьомій стадії"
    assert expand_uk_numbers("на 34-й сторінці") == "на тридцять четвертій сторінці"
    assert expand_uk_numbers("на 1-й поверх") == "на перший поверх"
    assert expand_uk_numbers("15-й загін") == "п'ятнадцятий загін"


def test_compound_prefix() -> None:
    assert compound_prefix(1) == "одно"
    assert compound_prefix(2) == "дво"
    assert compound_prefix(2, before_vowel=True) == "двох"
    assert compound_prefix(20) == "двадцяти"
    assert compound_prefix(34) == "тридцятичотири"
    assert compound_prefix(40) == "сорока"
    assert compound_prefix(90) == "дев'яносто"
    assert compound_prefix(100) == "сто"
    assert compound_prefix(225) == "двохсотдвадцятип'яти"
    assert compound_prefix(4000) == "чотиритисячо"


def test_number_and_word_joined_by_a_hyphen_are_one_word() -> None:
    assert expand_uk_numbers("бачиш 60-річного чоловіка") == "бачиш шістдесятирічного чоловіка"
    assert expand_uk_numbers("гуля з 200-річним досвідом") == "гуля з двохсотрічним досвідом"
    assert expand_uk_numbers("24-гранний кубик") == "двадцятичотиригранний кубик"
    assert expand_uk_numbers("40-тисячотонний дирижабль") == "сорокатисячотонний дирижабль"
    assert expand_uk_numbers("відзначила 15-річчя") == "відзначила п'ятнадцятиріччя"
    assert expand_uk_numbers("2-актна п'єса") == "двохактна п'єса"
    assert expand_uk_numbers("для 2-, 3- і 12-гранного кубика") == (
        "для дво-, три- і дванадцятигранного кубика"
    )


def test_callsign_with_a_capital_is_no_compound() -> None:
    assert (
        expand_uk_numbers("розвідгрупа 429-Альфа") == "розвідгрупа чотириста двадцять дев'ять-Альфа"
    )


def test_unit_abbreviation_is_written_out_in_the_form_the_number_asks_for() -> None:
    assert expand_uk_numbers("котушкові формати: 2 мм, 8 мм, 12 мм.") == (
        "котушкові формати: два міліметри, вісім міліметрів, дванадцять міліметрів."
    )
    assert expand_uk_numbers("Тут 60 кг.") == "Тут шістдесят кілограмів."
    assert expand_uk_numbers("понад 200 кГц") == "понад двісті кілогерців"
    assert expand_uk_numbers("Вікно 24 год збанкрутувало.") == (
        "Вікно двадцять чотири години збанкрутувало."
    )
    assert expand_uk_numbers("зі швидкістю 35 км/год.") == (
        "зі швидкістю тридцять п'ять кілометрів на годину."
    )
    assert expand_uk_numbers("за 10 км на південь") == "за десять кілометрів на південь"
    assert expand_uk_numbers("понад 1200 м у найглибшому місці") == (
        "понад тисячу двісті метрів у найглибшому місці"
    )


def test_unit_abbreviation_after_a_fraction_and_a_preposition() -> None:
    assert expand_uk_numbers("кулі калібру 4,46 мм.") == (
        "кулі калібру чотири цілих сорок шість сотих міліметра."
    )
    assert (
        expand_uk_numbers("вхід у мене на 4.5 мм.")
        == "вхід у мене на чотири з половиною міліметри."
    )
    assert expand_uk_numbers("зростом близько 173 см") == (
        "зростом близько ста сімдесяти трьох сантиметрів"
    )
    # Joined by a hyphen the unit describes the noun, and no preposition reaches the number.
    assert expand_uk_numbers("до 9-мм пістолета") == "до дев'ять міліметрів пістолета"


def test_degree_sign_with_a_scale() -> None:
    assert expand_uk_numbers("температура впала до -20°C.") == (
        "температура впала до мінус двадцяти градусів Цельсія."
    )
    assert expand_uk_numbers("зараз 5°") == "зараз п'ять градусів"


def test_signs_between_numbers_are_spoken() -> None:
    assert expand_uk_numbers("Скільки буде 1 + 2?") == "Скільки буде один плюс два?"
    assert expand_uk_numbers("Отже, 60 + 40 + 30 = 130 реалів.") == (
        "Отже, шістдесят плюс сорок плюс тридцять дорівнює сто тридцять реалів."
    )
    assert expand_uk_numbers("51 - 8 = 43") == "п'ятдесят один мінус вісім дорівнює сорок три"
    assert expand_uk_numbers("АЛКОГОЛЬ дає +1 до навичок") == "АЛКОГОЛЬ дає плюс один до навичок"
    assert expand_uk_numbers("по кубику 8 x 8 см.") == "по кубику вісім на вісім сантиметрів."
    assert (
        expand_uk_numbers("знайдено 3^20 пунктів.") == "знайдено три в двадцятому степені пунктів."
    )
    # A plus inside a name is not a sign.
    assert "KR+" in expand_uk_numbers("Квалсунд KR+2")
    # A dash between numbers without «=» stays a range.
    assert expand_uk_numbers("10-15") == "десять — п'ятнадцять"


def test_thousands_written_with_a_dot_and_lists_written_with_commas() -> None:
    assert expand_uk_numbers("під'єднано десь 20.000 свіжих напоїв.") == (
        "під'єднано десь двадцять тисяч свіжих напоїв."
    )
    assert expand_uk_numbers("ЯДРА 4,8,16,32 І 128 ПОШКОДЖЕНО.") == (
        "ЯДРА чотири, вісім, шістнадцять, тридцять два І сто двадцять вісім ПОШКОДЖЕНО."
    )
    # A version keeps its reading.
    assert expand_uk_numbers("людина моделі 1.0") == "людина моделі один нуль"


def test_decimal_before_an_ellipsis_is_not_a_countdown() -> None:
    assert expand_uk_numbers("125,11... Верховне командування.") == (
        "сто двадцять п'ять цілих одинадцять сотих... Верховне командування."
    )
    assert expand_uk_numbers("10... 9... 8...") == "десять... дев'ять... вісім..."


def test_number_that_starts_with_a_dot() -> None:
    assert expand_uk_numbers("під патрон .45 ACP") == "під патрон сорок п'ять ACP"
    assert (
        expand_uk_numbers("із ковзним затвором під .308.")
        == "із ковзним затвором під триста вісім."
    )
    assert (
        expand_uk_numbers("пару коробок набоїв .556.")
        == "пару коробок набоїв п'ять п'ятдесят шість."
    )
    assert expand_uk_numbers("сягає приблизно .96, закони") == (
        "сягає приблизно нуль цілих дев'яносто шість сотих, закони"
    )


def test_numbered_issue_and_a_number_already_called_a_number() -> None:
    assert expand_uk_numbers("випуск №12... Та забудь.") == "випуск номер дванадцять... Та забудь."
    assert expand_uk_numbers("На табличці номер #10.") == "На табличці номер десять."
    assert expand_uk_numbers("Реактор №3 несправний.") == "Реактор номер три несправний."


def test_digits_of_a_designation() -> None:
    assert expand_uk_numbers("каркас силової броні X-01.") == "каркас силової броні ікс нуль один."
    assert expand_uk_numbers("ящик — номер A-003.") == "ящик — номер а нуль нуль три."
    assert expand_uk_numbers("модель RC7024,") == "модель ер це сімдесят двадцять чотири,"
    assert expand_uk_numbers("Робочий журнал А-1190.") == "Робочий журнал а одинадцять дев'яносто."
    assert expand_uk_numbers("серійний номер: E50.100.1000.") == (
        "серійний номер: е п'ятдесят, сто, тисяча."
    )
    assert expand_uk_numbers("HDB41-0803.1300 (ПОВІШЕНИЙ)") == (
        "аш де бе сорок один, нуль вісім нуль три, тринадцять нуль нуль (ПОВІШЕНИЙ)"
    )
    assert expand_uk_numbers("Посвідчення водія S91328862.") == (
        "Посвідчення водія ес дев'ять один три два вісім вісім шість два."
    )
    assert expand_uk_numbers("Каталожний № J327.") == "Каталожний номер йот триста двадцять сім."


def test_word_next_to_a_number_is_not_spelled() -> None:
    assert expand_uk_numbers("FEV Кейн-9B у дії") == "FEV Кейн-дев'ять бе у дії"
    assert expand_uk_numbers("Чарлі-3") == "Чарлі-три"
    assert expand_uk_numbers("ОБРОБКИ 48-ALPHA.") == "ОБРОБКИ сорок вісім-ALPHA."
    assert expand_uk_numbers("у відсіках від 3B-Forward") == "у відсіках від три бе-Forward"
    assert expand_uk_numbers("15th") == "п'ятнадцятий"
    # The full stop of a sentence is not part of the designation.
    assert expand_uk_numbers("Дам тобі пораду, X6. Хочеш") == "Дам тобі пораду, ікс шість. Хочеш"


def test_capital_after_a_house_number_is_a_letter() -> None:
    assert expand_uk_numbers("Рю-де-Сен-Гілен, 33А?") == "Рю-де-Сен-Гілен, тридцять три а?"
    assert expand_uk_numbers("Рю-де-Сен-Гілен, 33Б, квартира 20.") == (
        "Рю-де-Сен-Гілен, тридцять три бе, квартира двадцять."
    )
    assert expand_uk_numbers("У розділі 2Б вказані") == "У розділі два бе вказані"
    # In a line set in capitals the ending of an ordinal is a capital too.
    assert expand_uk_numbers("НА 15-Й ДЕНЬ") == "НА п'ятнадцятий ДЕНЬ"


def test_code_is_read_digit_by_digit() -> None:
    assert expand_uk_numbers("Код: 485130.") == "Код: чотири вісім п'ять один три нуль."
    assert expand_uk_numbers("34825 на зв'язку.") == "три чотири вісім два п'ять на зв'язку."
    assert expand_uk_numbers("Введіть код доступу 9003.") == (
        "Введіть код доступу дев'ять нуль нуль три."
    )
    assert expand_uk_numbers("Розпочати самознищення. Код 0-0-1.") == (
        "Розпочати самознищення. Код нуль нуль один."
    )
    assert expand_uk_numbers("Її номер 005 1944 298.") == (
        "Її номер нуль нуль п'ять, один дев'ять чотири чотири, два дев'ять вісім."
    )
    # Two digits after «код» are a number, as people say them.
    assert expand_uk_numbers("за Кодом 31.") == "за Кодом тридцять один."


def test_amount_is_not_a_code() -> None:
    assert expand_uk_numbers("вартістю 4 000 000 реалів") == "вартістю чотири мільйони реалів"
    assert expand_uk_numbers("маючи лише 400 000 на рахунку") == (
        "маючи лише чотириста тисяч на рахунку"
    )
    assert expand_uk_numbers("заробив 14563 кришки") == (
        "заробив чотирнадцять тисяч п'ятсот шістдесят три кришки"
    )
    assert expand_uk_numbers("12500. Або беріть, або йдіть.") == (
        "дванадцять тисяч п'ятсот. Або беріть, або йдіть."
    )
    assert expand_uk_numbers("3 928 метрів") == "три тисячі дев'ятсот двадцять вісім метрів"


def test_leading_zero_is_heard() -> None:
    assert expand_uk_numbers('Вона називалася "Агент 006"') == (
        'Вона називалася "Агент нуль нуль шість"'
    )
    assert expand_uk_numbers("Співбесіда Волт-Тек №03") == "Співбесіда Волт-Тек номер нуль три"
    # A year, a time and a countdown are not codes.
    assert expand_uk_numbers("у 08-му") == "у восьмому"
    assert (
        expand_uk_numbers("з 09.00 до 18.00") == "з дев'ятої нуль нуль до вісімнадцятої нуль нуль"
    )


def test_numbers_inside_a_spoken_code_are_not_a_range() -> None:
    assert expand_uk_numbers("Код авторизації Зета-5-3-Кіло.") == (
        "Код авторизації Зета-п'ять-три-Кіло."
    )
    assert expand_uk_numbers("Авторизація гамма-7-1-епсилон.") == (
        "Авторизація гамма-сім-один-епсилон."
    )
    assert expand_uk_numbers("розіграти дабл-плей 4-6-3") == "розіграти дабл-плей чотири шість три"
    assert expand_uk_numbers("10-15") == "десять — п'ятнадцять"


def test_roman_numeral_after_a_name_is_a_number() -> None:
    assert expand_uk_numbers("взяти курс на Шозу II.") == "взяти курс на Шозу два."
    assert expand_uk_numbers("ПІП-БОЙ 3000 МАРК IV!") == "ПІП-БОЙ три тисячі МАРК чотири!"
    assert expand_uk_numbers("Фаза II: Знаряддя вбивства.") == "Фаза два: Знаряддя вбивства."
    assert expand_uk_numbers("розділ XIV, стаття 7c.") == "розділ чотирнадцять, стаття сім це."
    assert expand_uk_numbers("станція на Каріни III-a.") == "станція на Каріни три а."
    # One letter is a number only after a name.
    assert expand_uk_numbers("на орбіті Тау Кита V.") == "на орбіті Тау Кита п'ять."


def test_roman_numeral_after_a_regnal_name_is_an_ordinal_in_its_case() -> None:
    assert (
        expand_uk_numbers("Король Філіпп III, Марнотратник") == "Король Філіпп третій, Марнотратник"
    )
    assert expand_uk_numbers("статую Філіппа III править") == "статую Філіппа третього править"
    assert expand_uk_numbers("віч-на-віч із Філіппом III.") == "віч-на-віч із Філіппом третім."
    assert expand_uk_numbers("завдяки Філіппу II") == "завдяки Філіппу другому"
    assert expand_uk_numbers("стратеги: Радовід V Суворий та Емгир") == (
        "стратеги: Радовід п'ятий Суворий та Емгир"
    )
    assert expand_uk_numbers("корабель його величності Радовіда V, короля Реданії.") == (
        "корабель його величності Радовіда п'ятого, короля Реданії."
    )
    # A model with a man's name is still a number.
    assert expand_uk_numbers("називають його «Марк II» чи якось так.") == (
        "називають його «Марк два» чи якось так."
    )


def test_roman_century_is_an_ordinal() -> None:
    assert expand_uk_numbers("середина XXI століття?") == "середина двадцять першого століття?"
    assert expand_uk_numbers("як було заведено в V столітті.") == (
        "як було заведено в п'ятому столітті."
    )
    assert expand_uk_numbers("у II-му столітті") == "у другому столітті"


def test_letters_that_only_look_like_roman_numerals() -> None:
    for text in (
        "прикрасимо її під радіо W.I.V.S.!",
        "Він керував програмою F.E.V.",
        "Точка X суперечила б свідченням жінки",
        "логотип у формі літери V -- але",
        "U як Ультра, V як Вектор",
        "I bless the rains down in Africa.",
        "вежу вінчає X-подібний хрест",
        "Х-хто там?",
    ):
        assert expand_uk_numbers(text) == text
