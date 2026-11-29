"""Corpus-derived Ukrainian number rules for dialogue TTS.

Rules are ordered by match priority (most specific first). Expansion strategies
document how ``expand_uk_numbers()`` rewrites each span for TTS.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True, slots=True)
class NumberRule:
    """One number-normalization rule derived from voiced dialogue corpus."""

    id: str
    """Stable rule id used in logs and tests."""

    description: str
    """What the surface form means in dialogue."""

    pattern: re.Pattern[str]
    """Regex with named group ``num`` (and optional helpers)."""

    expand: str
    """Expansion strategy for TTS (human-readable contract)."""

    corpus_hits: int
    """Approximate token hits on source dialogue lines with digits."""

    examples: tuple[str, ...]
    """Short UK corpus examples (already translated)."""

    leave_as_is: bool = False
    """If true, do not expand to Ukrainian number-words (IDs, codes, caliber)."""


# A designation is built from digits and short runs of capitals: X6-88, RC7024, 0SC-527,
# CO2, А38, АК-47, 1408/ДЗ/54. A longer run or a word in mixed case (Ares2330, 48-ALPHA,
# Кейн-9) is a name and stays as written. One lowercase Latin letter counts too (7c, d4).
_CYRILLIC_CAPITALS = "А-ЯІЇЄҐ"
_CODE_LETTERS = (
    r"(?:(?<![A-Za-z])[A-Z]{1,3}(?![A-Za-z])"
    r"|(?<![A-Za-z])[a-z](?![A-Za-z])"
    rf"|(?<![{_CYRILLIC_CAPITALS}а-яіїєґ'’])[{_CYRILLIC_CAPITALS}]{{1,3}}(?![{_CYRILLIC_CAPITALS}а-яіїєґ'’]))"
)
# A dot joins only what is clearly the same designation: E50.100, 12.J.
_CODE_JOINT = r"(?:[-‑/]|\.(?=\d)|\.(?=[A-Z](?!\w)))?"
_CODE_PATTERN = (
    r"(?<![\w,'’])(?<!(?<!\.)\.)(?P<hash>[#№]\s?)?(?P<num>"
    rf"{_CODE_LETTERS}(?:{_CODE_JOINT}{_CODE_LETTERS})*{_CODE_JOINT}\d+"
    rf"(?:{_CODE_JOINT}(?:{_CODE_LETTERS}|\d+))*"
    # Digits first. «5-Й» and «33А» may be ordinals: the ordinal rule decides.
    r"|(?!\d+[-‑]?[ЙЯЕЄАУЮІЇХМ](?!\w))"
    rf"\d+(?:[-‑/]\d+)*{_CODE_JOINT}{_CODE_LETTERS}(?:{_CODE_JOINT}(?:{_CODE_LETTERS}|\d+))*"
    r")(?![\w'’])"
)

# Priority: first match wins for overlapping spans.
_RULES: tuple[NumberRule, ...] = (
    NumberRule(
        id="alnum_codename",
        description="Designations of letters and digits: synth names (X6-88, G5), models "
        "(RC7024, T-60), formulas (CO2), serial numbers (E50.100.1000), chess squares (d4).",
        pattern=re.compile(_CODE_PATTERN),
        expand="Each letter by its name, each group of digits as a number: up to three digits "
        "as written, four in pairs, a leading zero or five and more digit by digit "
        "(X6-88 → ікс шість вісімдесят вісім; A-003 → а нуль нуль три; "
        "RC7024 → ер це сімдесят двадцять чотири). Never a year or an amount.",
        corpus_hits=560,
        examples=(
            "Ви ставите під сумнів мої накази, X6?",
            "B5-92, ініціалізувати заводське скидання.",
            "Атмосфера Марса майже повністю складається з CO2.",
            "серійний номер: E50.100.1000.",
        ),
    ),
    NumberRule(
        id="date_day_month_year",
        description="Full date: day + Ukrainian month name + year (+ optional 'року').",
        pattern=re.compile(
            r"(?i)\b(?P<day>\d{1,2})\s+"
            r"(?P<month>січня|лютого|березня|квітня|травня|червня|липня|серпня|"
            r"вересня|жовтня|листопада|грудня)\s+"
            r"(?P<num>[12]\d{3})(?!\d)(?:\s*(?:року\b|р\.))?"
        ),
        expand="Ordinal day + month + year as '… року'; the day names the date or "
        "says when (22 жовтня 2077 → двадцять друге жовтня дві тисячі сімдесят сьомого року; "
        "з 23 жовтня 2077 року → з двадцять третього жовтня …).",
        corpus_hits=12,
        examples=(
            "22 жовтня 2077 року",
            "Автоматична активація була запланована на 1 січня 2078 року.",
            "Запис номер три… 26 лютого 2077 року. Час… 12:35.",
        ),
    ),
    NumberRule(
        id="date_day_month",
        description="Day + month name without a year, one day or two joined by і/та/чи.",
        # An abbreviated month counts only in front of a short year (6 ЛЮТ, '51):
        # ЛИСТ and ЛИП are words of their own in a line set in capitals.
        pattern=re.compile(
            r"(?<![\d.,:/'’-])(?P<num>\d{1,2})"
            r"(?:\s+(?P<conj>(?i:і|й|та|чи|або))\s+(?P<second>\d{1,2}))?\s+"
            r"(?:(?P<month>(?i:січня|лютого|березня|квітня|травня|червня|липня|серпня|"
            r"вересня|жовтня|листопада|грудня))(?![^\W\d_])"
            r"|(?P<abbr>СІЧ|ЛЮТ|БЕР|КВІТ|ТРАВ|ЧЕРВ|ЛИП|СЕРП|ВЕР|ЖОВТ|ЛИСТ|ГРУД)\.?(?=,?\s*['’]\d{2}))"
        ),
        expand="Neuter ordinal: genitive where the date says when (повернувся 14 травня → "
        "чотирнадцятого травня), nominative where it names the day (на 4 березня → на четверте "
        "березня; день народження — 11 червня → одинадцяте червня).",
        corpus_hits=34,
        examples=(
            "Коли я повернувся сюди 14 травня, Комуна вже впала.",
            "Ми все ще орієнтуємося на 4 березня.",
            "'М' згадується 9 і 15 березня.",
        ),
    ),
    NumberRule(
        id="year_range",
        description="Two years joined by a dash before роки/років (vintages, reigns).",
        pattern=re.compile(
            r"(?i)(?<![\d.,])(?P<a>[12]\d{3})\s*[-–—‑]\s*(?P<num>[12]\d{3})(?=\s+рок(?:и|ів)\b)"
        ),
        expand="Both years as ordinals in the case of the noun "
        "(1245–1254 роки → тисяча двісті сорок п'ятий — тисяча двісті п'ятдесят четвертий роки).",
        corpus_hits=3,
        examples=(
            "Тут 1245–1254 роки...",
            "Вина врожаїв 1255–1264 років...",
        ),
    ),
    NumberRule(
        id="short_year",
        description="Year cut to two digits behind an apostrophe ('51, '08-му).",
        # Not after a letter (п'ять) and not a ratio ('50/50'). Whether the
        # apostrophe opens a quote instead ('20') is decided from the context
        # by the handler, which then reads the number as it was read before.
        pattern=re.compile(
            r"(?i)(?<![\w'’])['’](?P<num>\d{2})(?![\d/])(?:-(?P<suf>го|му|й|м|х)\b)?"
        ),
        expand="Ordinal without the apostrophe, in the case the context asks for "
        "(у '26 році → у двадцять шостому році; з '27 по '29 рік → "
        "з двадцять сьомого по двадцять дев'ятий рік; липня '53 → липня п'ятдесят третього).",
        corpus_hits=85,
        examples=(
            "У '26 році вона отримала премію.",
            "Бунти тривали з '27 по '29 рік",
            "дійсна до липня '53.",
            "висадилася у '08-му",
        ),
    ),
    NumberRule(
        id="century",
        description="Century number before століття / столітті.",
        pattern=re.compile(
            r"(?i)(?<![\d.,-])(?P<num>\d{1,2})\s+(?P<word>столітті|століттям|століттю|століття)\b"
        ),
        expand="Neuter ordinal in the case of the noun "
        "(у 17 столітті → у сімнадцятому столітті; до 24 століття → до двадцять четвертого століття).",
        corpus_hits=8,
        examples=(
            "Виявляється, у 17 столітті під час злив",
            "Марс нарешті доріс до 24 століття.",
        ),
    ),
    NumberRule(
        id="year_with_roku",
        description="Year before рік/року/році/роком or 'р.', 'у 2077-му', decade '1980-х', "
        "and a bare 19xx/20xx after у/в that closes the phrase.",
        # A year is any three- or four-digit number in front of the singular
        # forms: 1269 року, 2285 році, 964 рік. 'Років' and 'роки' count years
        # and belong to duration_unit. Digits on either side keep the pattern
        # out of larger numbers (82000 років, 200000 кришок).
        pattern=re.compile(
            r"(?i)(?:"
            r"(?<![\d.,:/'’-])(?P<num>\d{3,4})"
            r"(?:\s+(?P<word>рік|року|році|роком)\b|\s*(?P<abbr>р\.)(?![^\W\d_]))"
            r"|(?:\bу|\bв)\s+(?P<loc>(?:19|20)\d{2})-м[уы]\b"
            r"|(?<![\d.,])(?P<decade>(?:19|20)\d{2})-х\b"
            r"|(?:\bу|\bв)\s+(?P<bare>(?:19|20)\d{2})(?![\d-])(?!\s+[^\W\d_])"
            r")"
        ),
        expand="Ordinal in the case of the noun: 'у 2285 році' → 'у дві тисячі двісті "
        "вісімдесят п'ятому році', '1269 року' → 'тисяча двісті шістдесят дев'ятого року', "
        "'за 2077 рік' → 'за дві тисячі сімдесят сьомий рік', '2275 р.' → '… п'ятого року'; "
        "'у 2077-му' → 'у дві тисячі сімдесят сьомому'; '1980-х' → 'тисяча дев'ятсот вісімдесятих'.",
        corpus_hits=120,
        examples=(
            "Від імені всіх нас у 2077 році…",
            "Битви - це так у 2077-му.",
            "наприкінці 2044 року містер Бредбертон нарешті досяг успіху",
            "фільми 1980-х",
            "Я був у Ривії 1268 року, під час різні.",
            "Пам'ятаєш 964 рік?",
        ),
    ),
    NumberRule(
        id="time_hhmm",
        description="Clock time HH:MM.",
        pattern=re.compile(r"\b(?P<hour>\d{1,2}):(?P<num>\d{2})\b"),
        expand="Hours + minutes in Ukrainian "
        "(19:04 → дев'ятнадцята нуль чотири / дев'ятнадцята година нуль чотири).",
        corpus_hits=9,
        examples=(
            "Нагляд починається о, в біса, 19:04.",
            "Час… 12:35.",
            "Шоу починається рівно о 21:00.",
        ),
    ),
    NumberRule(
        id="time_hhmm_dot",
        description="Clock time written with a dot (09.00, з 18.00). Not versions.",
        # Lookbehinds are fixed-width. Leading-zero hours are clocks even alone.
        # A trailing unit or % means it was a decimal, so those spans are left
        # to the percent / duration rules.
        pattern=re.compile(
            r"(?i)(?:(?<=\sз\s)|(?<=\sдо\s)|(?<=\sо\s)|(?<=\sоб\s)"
            r"|(?<=^з\s)|(?<=^до\s)|(?<=^о\s)|(?<=^об\s)"
            r"|(?=0\d))"
            r"\b(?P<hour>\d{1,2})\.(?P<num>[0-5]\d)\b"
            r"(?!\s*(?:%|відсот|градус|метр|кілометр|км\b|грн|гривн))"
        ),
        expand="Same as HH:MM, case from the preposition "
        "(з 09.00 до 18.00 → з дев'ятої нуль нуль до вісімнадцятої нуль нуль). "
        "Bare 1.0 / 5.56 stay versions.",
        corpus_hits=4,
        examples=(
            "Години роботи: з 09.00 до 18.00.",
            "з 9.00",
            "до 18.00",
            "о 09.00",
        ),
    ),
    NumberRule(
        id="military_hours",
        description="Hours written as four digits in a range: з 0600 до 1800.",
        pattern=re.compile(
            r"(?i)(?<=\bз\s)(?P<first>(?:[01]\d|2[0-3])[0-5]\d)\s+до\s+"
            r"(?P<num>(?:[01]\d|2[0-3])[0-5]\d)(?!\d)"
        ),
        expand="Both as clock times in the genitive "
        "(з 0600 до 1800 → з шостої нуль нуль до вісімнадцятої нуль нуль).",
        corpus_hits=2,
        examples=("за межами міста з 0600 до 1800 за місцевим часом",),
    ),
    NumberRule(
        id="ordinal_before_noun",
        description="A number that the noun after it makes an ordinal: floor, hour, day of the month.",
        pattern=re.compile(
            r"(?i)(?<![\d.,:/'’-])(?P<num>\d{1,2})\s+"
            r"(?P<word>поверсі|поверху|поверх|годині|числа|калібру|ранку|вечора)(?![^\W\d_])"
        ),
        expand="Ordinal in the gender and case of the noun (на 8 поверсі → на восьмому поверсі; "
        "о 8 годині → о восьмій годині); before ранку / вечора the hour takes its case from the "
        "preposition (з 10 вечора до 6 ранку → з десятої вечора до шостої ранку).",
        corpus_hits=8,
        examples=(
            "час тиші — з 10 вечора до 6 ранку.",
            "ви не по квартиру на 8 поверсі?",
        ),
    ),
    NumberRule(
        id="word_chain",
        description="Numbers inside a spoken code of words: Зета-5-3-Кіло, гамма-7-1-епсилон.",
        pattern=re.compile(r"(?<=[^\W\d_][-‑])(?P<num>\d{1,2}(?:[-‑]\d{1,2})+)(?=[-‑][^\W\d_])"),
        expand="Each number as a cardinal, the hyphens kept: a code is not a range "
        "(Зета-5-3-Кіло → Зета-п'ять-три-Кіло).",
        corpus_hits=7,
        examples=("Код авторизації Зета-5-3-Кіло",),
    ),
    NumberRule(
        id="phone_hyphen",
        description="Hyphenated phone / catalogue numbers (005-02-55-211) and codes dictated "
        "digit by digit (0-0-1).",
        # 3+ groups, or 2+ groups that start with 0 so 10-15 stays a range.
        pattern=re.compile(
            r"\b(?P<num>0\d{1,3}(?:[-–—‑]\d{2,4})+|\d{2,4}(?:[-–—‑]\d{2,4}){2,}"
            r"|(?<![-‑])\d(?:[-–—‑]\d){2,}(?![-‑\w]))\b"
        ),
        expand="Each digit spoken, a pause between groups (005-02 → нуль нуль п'ять, нуль два; "
        "0-0-1 → нуль нуль один).",
        corpus_hits=10,
        examples=(
            "Телефонуйте за номером 005-02-55-211",
            "005-02-55-211",
            "Розпочати самознищення. Код 0-0-1.",
        ),
    ),
    NumberRule(
        id="leading_zero",
        description="A number written with a leading zero is a code: 005, 006.",
        # Not a decimal, a time or a date; not «№03» (its own rule) and not «у 08-му» (a year).
        pattern=re.compile(
            r"(?<![\d,:/'’‑#№-])(?<!(?<!\.)\.)(?<![#№]\s)(?P<num>0\d{1,5})"
            r"(?!\d|[.,:/‑-]\d|[-‑]?[^\W\d_])"
        ),
        expand="Digit by digit, so the zeros are heard (Агент 006 → Агент нуль нуль шість).",
        corpus_hits=12,
        examples=('Вона називалася "Агент 006"',),
    ),
    NumberRule(
        id="radio_hour",
        description="Radio Freedom style 'N година …'.",
        pattern=re.compile(r"(?i)\b(?P<num>\d{1,2})\s+година\b"),
        expand="Cardinal/ordinal hour + 'година' as already in text "
        "(11 година ранку → одинадцята година ранку).",
        corpus_hits=20,
        examples=(
            "11 година вечора.",
            "11 година ранку на Радіо Свобода…",
            "2 години ночі на Радіо Свобода.",
        ),
    ),
    NumberRule(
        id="percent",
        description="Percentages with % or 'відсотк…'.",
        pattern=re.compile(
            r"(?i)(?<![\d.,])(?P<num>\d+(?:[.,]\d+)?)\s*(?:%|відсотк(?:ів|и|а|у)?\b)"
        ),
        expand="Number + 'відсотків/відсотки' with correct genitive.",
        corpus_hits=73,
        examples=(
            "25% прибутку передається…",
            "35% алкоголю за об'ємом.",
            "Довірчий інтервал… 2,74%.",
            "25 відсотків... 50 відсотків... 75 відсотків...",
        ),
    ),
    NumberRule(
        id="caps_amount",
        description="Bottlecap prices / rewards.",
        pattern=re.compile(r"(?i)(?P<num>\d{1,6})\s*криш(?:ок|ки|ками|кам|ках|ка)?\b"),
        expand="Cardinal + 'кришок' (genitive plural for amounts).",
        corpus_hits=334,
        examples=(
            "100 кришок плюс пиво.",
            "250 кришок... авансом.",
            "Мені потрібно 2000 кришок.",
        ),
    ),
    NumberRule(
        id="vault_id",
        description="Vault / Сховище numbers — identifiers, not years.",
        pattern=re.compile(r"(?i)\b(?:сховищ(?:е|а|у|ем|і)|vault)\s*[#№]?\s*(?P<num>\d{1,3})\b"),
        expand="Keep noun, expand id as cardinal (Сховище 81 → Сховище вісімдесят один).",
        corpus_hits=145,
        examples=(
            "Чули про Сховище 81?",
            "записи зі Сховища 111",
            "вам завжди будуть раді у Сховищі 81",
        ),
    ),
    NumberRule(
        id="duration_unit",
        description="Count + time unit (years/hours/minutes/days/weeks), incl. decimals.",
        pattern=re.compile(
            r"(?i)(?<![\d.,])(?P<num>\d{1,4}(?:[.,]\d+)?)\s*"
            r"(?P<unit>хв\.?|хвилин(?:и|у|ами)?|сек(?:унд(?:и|у|ами)?)?|"
            r"годин(?:и|у|ами)?|дн(?:і|ів|я)|день|тижн(?:і|ів|я)|"
            r"рок(?:и|ів|у|ом)|місяц(?:і|ів|я|ь))\b"
        ),
        expand="Cardinal/decimal agreeing with unit "
        "(200 років → двісті років; 5,02 секунди → п'ять цілих дві сотих секунди).",
        corpus_hits=203,
        examples=(
            "200 років, а вона все ще працює.",
            "близько 8 чи 9 років тому",
            "24 години в добі, 24 пива в ящику.",
            "Кричали 5,02 секунди.",
            "будуть готові за 13.2 години",
        ),
    ),
    NumberRule(
        id="metric_unit",
        description="A quantity with an abbreviated unit: 5 мм, 173 см, 60 кг, 24 год, 35 км/год, 9-мм.",
        # Case-sensitive: кГц, and «М» / «КМ» in a line set in capitals are not units.
        pattern=re.compile(
            r"(?<![\d.,])(?P<num>\d{1,5}(?:[.,]\d+)?)(?:\s|[-‑])?"
            r"(?P<unit>км/год|кГц|мм|см|кг|год)(?![^\W\d_/])"
        ),
        expand="The number, then the unit in words in the form the number asks for "
        "(2 мм, 8 мм → два міліметри, вісім міліметрів; близько 173 см → близько ста сімдесяти "
        "трьох сантиметрів; 4,46 мм → чотири цілих сорок шість сотих міліметра).",
        corpus_hits=32,
        examples=(
            "котушкові формати: 2 мм, 8 мм, 12 мм",
            "зі швидкістю 35 км/год.",
        ),
    ),
    NumberRule(
        id="power",
        description="A power written with a caret: 3^20.",
        pattern=re.compile(r"(?<![\d.,])(?P<base>\d{1,4})\^(?P<num>\d{1,3})(?!\d)"),
        expand="Base, then the exponent as an ordinal (3^20 → три в двадцятому степені).",
        corpus_hits=1,
        examples=("знайдено 3^20 пунктів.",),
    ),
    NumberRule(
        id="leading_dot",
        description="A number that starts with a dot: a calibre (.45, .308) or a fraction (.96).",
        pattern=re.compile(r"(?<![\w.])\.(?P<num>\d{2,6})(?![\d\w])"),
        expand="A calibre is read as a number without the dot (.308 → триста вісім); "
        "anything else as a fraction of one (.96 → нуль цілих дев'яносто шість сотих).",
        corpus_hits=9,
        examples=(
            "пістолет-кулемет під патрон .45 ACP",
            "сягає приблизно .96, закони фізики",
        ),
    ),
    NumberRule(
        id="distance_unit",
        description="Distance with metric unit.",
        pattern=re.compile(
            r"(?i)(?<![\d.,])(?P<num>\d{1,5}(?:[.,]\d+)?)\s*"
            r"(?P<unit>м\b|метр(?:и|ів|а)|км\b|кілометр(?:и|ів|а))\b"
        ),
        expand="Cardinal/decimal + unit words; «м» and «км» are written out "
        "(понад 1200 м → понад тисячу двісті метрів).",
        corpus_hits=5,
        examples=(
            "в межах 300 метрів",
            "понад 100 метрів",
            "3 928 метрів",
        ),
    ),
    NumberRule(
        id="temperature",
        description="Temperature in degrees.",
        pattern=re.compile(
            r"(?i)(?<![\d.,])(?P<num>-?\d{1,3}(?:[.,]\d+)?)\s*"
            r"(?:°(?:\s?(?P<scale>[CСFФ])(?![^\W\d_]))?|градус(?:и|ів|а)?\b)"
        ),
        expand="Cardinal/decimal + agreeing 'градус' form; X,5 reads 'з половиною' "
        "(173,5 градуса → сто сімдесят три з половиною градуси); "
        "keep scale words (Фаренгейт) as-is.",
        corpus_hits=5,
        examples=(
            "173,5 градуса за Фаренгейтом",
            "температурою до 56 градусів",
            "під кутом 45 градусів",
        ),
    ),
    NumberRule(
        id="deal_split",
        description="Percentage-like deals 'N на M' without % sign.",
        pattern=re.compile(r"(?i)\b(?P<a>\d{1,3})\s+на\s+(?P<num>\d{1,3})\b"),
        expand="Both cardinals: 'сімдесят на тридцять'.",
        corpus_hits=15,
        examples=(
            "70 на 30 і цуценя. Без обговорень.",
            "60 на 40, серйозно? Спробуйте 90 на 10.",
        ),
    ),
    NumberRule(
        id="ratio_slash",
        description="Slash ratios; special-case 24/7.",
        pattern=re.compile(r"\b(?P<a>\d{1,4})\s*/\s*(?P<num>\d{1,4})\b"),
        expand="24/7 → 'двадцять чотири на сім'; other ratios → 'N з M' / 'N на M'.",
        corpus_hits=5,
        examples=(
            "я маю бути на зв'язку 24/7",
            "Галерея відкрита 24/7! 24/7!",
        ),
    ),
    NumberRule(
        id="countdown",
        description="Dramatic countdown '10... 9... 8...'.",
        # Not the tail of a decimal (125,11...) and not a numbered issue (№12...).
        pattern=re.compile(r"(?<![\d.,#№])(?<![#№]\s)\b(?P<num>\d{1,2})\.\.\."),
        expand="Each integer as cardinal; keep pause dots as short pauses.",
        corpus_hits=32,
        examples=(
            "10... 9... 8... 7...",
            "5... 4... 3... 2... 1...",
            "1...",
        ),
    ),
    NumberRule(
        id="hash_id",
        description="Hash / № identifiers (docking bay, reactor, rule numbers).",
        pattern=re.compile(r"[#№]\s*(?P<num>\d{1,6})\b"),
        expand="Optional 'номер' + cardinal (№113 → номер сто тринадцять).",
        corpus_hits=14,
        examples=(
            "Порада Підземки №113…",
            "Реактор №3 на нижньому рівні несправний.",
            "інтерв'ю Волт-Тек №03",
        ),
    ),
    NumberRule(
        id="hyphen_ordinal",
        description="Ordinal / case tails with optional ASCII/Unicode hyphen: "
        "15-го, 15го, 15‑го, 1ша, 2-ге, 15-х, 15-ти.",
        pattern=re.compile(
            r"(?i)\b(?P<num>\d{1,4})(?:[-–—‑])?"
            r"(?P<suf>[тшгм]?(?:ого|ому|ими|им|ий|ої|ою|ій)|тих|их|ми|го|му|"
            r"ту|шу|гу|тю|ті|ї|й|ша|га|тя|та|ма|ше|ге|тє|те|ти|я|е|є|а|і|х|м)\b"
        ),
        expand="Ordinal (or genitive cardinal for -ти/-х) from the written ending "
        "(15-го → п'ятнадцятого; 15го → same; 2-х → двох; 15-ти → п'ятнадцяти; "
        "по 5-ту → по п'яту; 80-ті → вісімдесяті; між 50-ми і 70-ми → між п'ятдесятими і "
        "сімдесятими). «-й» is the feminine locative before a noun in -і (на 7-й стадії).",
        corpus_hits=80,
        examples=(
            "15-го",
            "15го",
            "з 15-го числа",
            "на 15-му рівні",
            "1-й",
            "1ша",
            "2-ге",
            "2-х",
            "15-ти",
            "15-ої",
            "15-ій",
        ),
    ),
    NumberRule(
        id="digit_compound",
        description="A compound written with a number: 20-річний, 200-річну, 15-річчя. "
        "The second half is lowercase: «429-Альфа» is a callsign.",
        pattern=re.compile(
            r"(?<![\d.,:/'’-])(?P<num>\d{1,4})[-‑](?P<word>[а-яіїєґ'’]{4,})(?![^\W\d_])"
        ),
        expand="The number as a prefix, written together "
        "(20-річний → двадцятирічний; 200-річну → двохсотрічну; 34-річний → тридцятичотирирічний).",
        corpus_hits=60,
        examples=(
            "гуля з 200-річним досвідом продажів",
            "24-гранний кубик",
        ),
    ),
    NumberRule(
        id="hanging_compound",
        description="The first halves of a list of compounds: 2-, 3- і 12-гранного.",
        pattern=re.compile(
            r"(?i)(?<![\d.,:/'’-])(?P<num>\d{1,3})[-‑](?=,|\s+(?:і|й|та|чи|або)\s+\d)"
        ),
        expand="The prefix with its hyphen kept (2-, 3- і 12-гранного → дво-, три- і дванадцятигранного).",
        corpus_hits=2,
        examples=("результат для 2-, 3-, 4-, 6- і 12-гранного кубика",),
    ),
    NumberRule(
        id="code_word_number",
        description="Three or four digits named a code or a password: код доступу 9003.",
        pattern=re.compile(
            r"(?i)\b(?:код|парол|шифр|комбінаці|пін)[^\W\d_]*(?:\s+[^\W\d_]+){0,2}"
            r"[\s:—–-]*[\"«“„']?(?P<num>\d{3,4})(?![\w-]|[.,:/]\d)"
        ),
        expand="Digit by digit (код доступу 9003 → код доступу дев'ять нуль нуль три).",
        corpus_hits=2,
        examples=("Введіть код доступу 9003.",),
    ),
    NumberRule(
        id="en_ordinal",
        description="English ordinal suffixes left in UK text: 1st, 2nd, 3rd, 15th.",
        pattern=re.compile(r"(?i)\b(?P<num>\d{1,4})(?P<suf>st|nd|rd|th)\b"),
        expand="Ukrainian masculine nominative ordinal (15th → п'ятнадцятий).",
        corpus_hits=11,
        examples=("1st", "2nd", "3rd", "15th"),
    ),
    NumberRule(
        id="numeric_range",
        description="Bare numeric ranges 10-15 / 70-30 (not ordinal tails).",
        pattern=re.compile(r"\b(?P<a>\d{1,4})[-–—‑](?P<num>\d{1,4})\b"),
        expand="Both ends as cardinals with a spoken dash (10-15 → десять — п'ятнадцять).",
        corpus_hits=20,
        examples=("10-15", "70-30", "10–15"),
    ),
    NumberRule(
        id="decimal_or_version",
        description="Decimals and version/model numbers (1.0, 5.56, 2,74).",
        pattern=re.compile(r"\b(?P<whole>\d+)(?P<sep>[.,])(?P<num>\d+)\b"),
        expand="Versions/calibers: digit-by-digit or 'п'ять п'ятдесят шість'; "
        "true decimals: 'ціла/цілих … десятих'. Context-dependent.",
        corpus_hits=19,
        examples=(
            "людина моделі 1.0",
            "пару коробок 5.56",
            "кричали 5,02 секунди",
            "0,04 відсотка",
        ),
    ),
    NumberRule(
        id="year_bare_fallout",
        description="Remaining 19xx/20xx years without 'року' (titles, product names).",
        # Exclude round thousands (2000 caps/volts) — those stay cardinal. A
        # word right after the number means it counts something (1937 боїв),
        # so only a number that closes its phrase is read as a year.
        pattern=re.compile(
            r"(?<![\d.,:/'’-])(?P<num>19[1-9]\d|20(?:0[1-9]|[1-9]\d)|229\d)(?![\d-])"
            r"(?![.,:/]\d)(?!\s+[^\W\d_])"
        ),
        expand="Prefer year reading ('дві тисячі сімдесят восьмий') unless "
        "nearby words imply a plain count/voltage/price (then cardinal).",
        corpus_hits=12,
        examples=(
            "голозаписі «Менеджер міста 2078»",
            "Спеціальне видання 2076.",
        ),
    ),
    NumberRule(
        id="bare_thousands_plus",
        description="Bare integers ≥1000 (prices without 'кришок', large counts, store #).",
        pattern=re.compile(r"\b(?P<num>[1-9]\d{3,8})\b"),
        expand="Cardinal; if nearby currency words missing, still cardinal "
        "(not year unless year rule already matched).",
        corpus_hits=60,
        examples=(
            "1000. Або беріть, або йдіть.",
            "магазин номер 1518",
            "директиву 7395",
            "1162 обличчя",
        ),
    ),
    NumberRule(
        id="bare_int",
        description="Remaining bare integers (counts, prices, lottery numbers, levels).",
        pattern=re.compile(r"\b(?P<num>\d{1,3})\b"),
        expand="Default cardinal. Prefer genitive after 'з/із/до/близько'. "
        "Lottery/list forms 'Номер 13' → 'номер тринадцять'.",
        corpus_hits=1125,
        examples=(
            "4 із 5 людей страждають від радіаційного отруєння.",
            "13. Номер 13.",
            "150. Це все, що я можу заплатити.",
            "111? Це ж те Сховище…",
        ),
    ),
)


def iter_number_rules() -> Iterator[NumberRule]:
    """Yield rules in match priority order."""
    yield from _RULES


def classify_number_spans(text: str) -> list[tuple[NumberRule, re.Match[str]]]:
    """Return non-overlapping rule matches for ``text`` (priority order)."""
    if not text or not any(ch.isdigit() for ch in text):
        return []

    occupied: list[tuple[int, int]] = []
    hits: list[tuple[NumberRule, re.Match[str]]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for rule in _RULES:
        for match in rule.pattern.finditer(text):
            start, end = match.span()
            if _overlaps(start, end):
                continue
            occupied.append((start, end))
            hits.append((rule, match))

    hits.sort(key=lambda item: item[1].start())
    return hits
