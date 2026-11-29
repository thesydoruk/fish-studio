"""Expand Arabic numerals in Ukrainian dialogue to spoken words for TTS."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Callable

from fish_studio.textnorm.uk_dialog_number_rules import NumberRule, classify_number_spans
from fish_studio.textnorm.uk_numwords import (
    cardinal,
    cardinal_genitive,
    clock_minutes,
    code_number,
    compound_prefix,
    decimal_words,
    digit_words,
    half_words,
    letter_name,
    ordinal,
    phone_words,
    roman_value,
    version_words,
    year_words,
)

_UK_LANGS = frozenset({"uk", "ua", "ukrainian", "uk-ua", "uk_ua"})


def should_expand_numbers(language: str | None) -> bool:
    """True for Ukrainian (and when language is unset, which is the training default)."""
    if not language:
        return True
    return language.strip().lower().replace(
        "-", "_"
    ) in _UK_LANGS or language.strip().lower().startswith("uk")


# «3 928 метрів»: one to three digits, then groups of three. «005 1944 298» is not an amount.
_THOUSANDS_SPACE_RE = re.compile(r"(?<![\d.,])([1-9]\d{0,2})((?:\s\d{3})+)(?!\d)")
_SPACED_AMOUNT_RE = re.compile(r"[1-9]\d{0,2}(?: \d{3})+")
# Groups of digits dictated with spaces, and a string of five digits and more.
_DIGIT_GROUPS_RE = re.compile(r"(?<![\w.,:/‑-])\d{1,4}(?: \d{1,4}){2,}(?![\w]|[.,:/‑-]\d)")
_LONG_DIGITS_RE = re.compile(r"(?<![\w.,:/‑-])\d{5,20}(?![\w%]|[.,:/‑-]\d)")


def _spell_out_digit_strings(text: str) -> str:
    """Read codes digit by digit before the rules take them for amounts."""

    def groups(found: re.Match[str]) -> str:
        span = found.group(0)
        parts = span.split(" ")
        dictated = any(len(part) > 1 and part.startswith("0") for part in parts)
        if not dictated or _SPACED_AMOUNT_RE.fullmatch(span):
            return span
        return ", ".join(digit_words(part) for part in parts)

    def long(found: re.Match[str]) -> str:
        digits = found.group(0)
        # An amount is round or counts the noun after it; a code does neither.
        amount = (
            digits[0] != "0"
            and len(digits) <= 9
            and (digits.endswith("00") or _COUNTED_NOUN_AFTER_RE.match(found.string, found.end()))
        )
        return digits if amount else digit_words(digits)

    return _LONG_DIGITS_RE.sub(long, _DIGIT_GROUPS_RE.sub(groups, text))


# Roman numerals written with I, V and X. Two letters and more are a number wherever they
# stand. One letter is a number before «століття», and I or V also after a name
# («Радовід V», «Кассіопея I»); X alone is the letter.
#
# After a name the numeral is a cardinal: «Порріма II» is a planet, «Марк IV» a model. A
# person is «Філіпп Третій», and nothing in the line tells the two apart (Stanza tags a
# planet as a given name too), so the people are listed here. Add a name in the nominative;
# it has to be masculine and end in a hard consonant, the forms below are built for that.
_REGNAL_NAMES = ("Філіпп", "Гійом", "Радовід", "Геревард", "Гаутен")
# Ending of the name → case of the ordinal. The dative and the locative share «третьому»,
# the accusative of a person is the genitive, the vocative keeps the nominative.
_REGNAL_ENDINGS = {
    "": "nom",
    "е": "nom",
    "а": "gen",
    "у": "loc",
    "ові": "loc",
    "і": "loc",
    "ом": "instr",
}
_REGNAL_FORMS: dict[str, str] = {
    name.casefold() + ending: case
    for name in _REGNAL_NAMES
    for ending, case in _REGNAL_ENDINGS.items()
}
_ROMAN_RE = re.compile(
    r"(?<![\w.'’‑-])(?P<roman>(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3}))(?![\w'’])(?!\.\w)"
    r"(?P<suffix>[-‑][A-Za-z](?![\w'’‑-]))?"
)
_CENTURY_AFTER_RE = re.compile(r"\s+століт")
_ORDINAL_TAIL_RE = re.compile(
    r"[-‑](?:[тшгм]?(?:ого|ому|ими|им|ий|ої|ою|ій)|го|му|ту|шу|гу|ті|й|я|е|є|а|х|м)(?![^\W\d_])"
)


def _roman_words(match: re.Match[str]) -> str:
    numeral = match.group("roman")
    after = match.string[match.end("roman") :]
    century = _CENTURY_AFTER_RE.match(after)
    joined = after[:1] in ("-", "‑") and after[1:2].isalnum()
    if len(numeral) == 1 and not century:
        name = _word_before(match)
        named = len(name) >= 3 and name[0].isupper() and not name[0].isascii()
        if numeral == "X" or not named or (joined and not match.group("suffix")):
            return match.group(0)
    value = roman_value(numeral)
    if century or _ORDINAL_TAIL_RE.match(after):
        # «XXI століття», «II-го»: the rules for digits know the ending and the case.
        return str(value)
    if match.group("suffix"):
        return f"{cardinal(value)} {letter_name(match.group('suffix')[1])}"
    if joined:
        return match.group(0)
    regnal = _REGNAL_FORMS.get(_word_before(match).casefold())
    if regnal is not None:
        return ordinal(value, gender="masc", case=regnal)  # «Філіппа III» → «Філіппа третього»
    return cardinal(value)


def _spell_out_roman(text: str) -> str:
    if not ("I" in text or "V" in text or "X" in text):
        return text
    return _ROMAN_RE.sub(_roman_words, text)


# «20.000 напоїв»: three digits after the dot and a noun after them is a count.
_THOUSANDS_DOT_RE = re.compile(r"(?<![\w.,])([1-9]\d{0,2})\.(\d{3})(?=\s+[а-яіїєґ])")
# «4,8,16,32» lists numbers; a decimal has one comma.
_COMMA_LIST_RE = re.compile(r"(?<![\d.,])\d+(?:,\d+){2,}(?![\d,])")
# Signs between numbers, and a plus in front of one. «KR+2» is a name: no letter before.
_SIGNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<=\d)\s+[-−–]\s+(?=\d+\s*=)"), " мінус "),
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), " плюс "),
    (re.compile(r"(?<![\w.,+])\+(?=\d)"), "плюс "),
    (re.compile(r"(?<=\d)\s*=\s*(?=\d)"), " дорівнює "),
    (re.compile(r"(?<=\d)\s+[xх×]\s+(?=\d)"), " на "),
)


def _spell_out_signs(text: str) -> str:
    text = _THOUSANDS_DOT_RE.sub(r"\1\2", text)
    text = _COMMA_LIST_RE.sub(lambda found: found.group(0).replace(",", ", "), text)
    for pattern, word in _SIGNS:
        text = pattern.sub(word, text)
    return text


NounGenders = Callable[[str], Mapping[int, str]]
"""Text → {start offset of a noun: "fem" | "neut"}; masculine nouns need no entry."""


class _GenderLookup:
    """Asks the tagger once, and only when a number ending in 1 or 2 needs it."""

    def __init__(self, text: str, tagger: NounGenders) -> None:
        self._text = text
        self._tagger = tagger
        self._found: Mapping[int, str] | None = None

    def at(self, offset: int) -> str | None:
        if self._found is None:
            self._found = self._tagger(self._text)
        return self._found.get(offset)


# Per call and per thread: the server prepares several requests at once.
_GENDERS: ContextVar[_GenderLookup | None] = ContextVar("noun_genders", default=None)


def expand_uk_numbers(text: str, *, noun_genders: NounGenders | None = None) -> str:
    """Replace digit spans covered by dialogue rules with Ukrainian words.

    ``noun_genders`` tells «дві дівчини» from «два роки»: it is given the text
    and returns the feminine and neuter nouns by offset. Without it «один» and
    «два» stay masculine except before the units the rules know themselves.
    """
    if not text:
        return text
    text = _spell_out_roman(text)
    if not any(ch.isdigit() for ch in text):
        return text

    text = _spell_out_digit_strings(text)
    # "3 928 метрів" → "3928 метрів" so distance/bare rules can match.
    text = _THOUSANDS_SPACE_RE.sub(
        lambda found: found.group(1) + "".join(found.group(2).split()), text
    )
    text = _spell_out_signs(text)

    hits = classify_number_spans(text)
    if not hits:
        return text

    lookup = _GENDERS.set(_GenderLookup(text, noun_genders) if noun_genders else None)
    try:
        pieces: list[str] = []
        cursor = 0
        for rule, match in hits:
            pieces.append(text[cursor : match.start()])
            pieces.append(_expand_match(rule, match))
            cursor = match.end()
        pieces.append(text[cursor:])
    finally:
        _GENDERS.reset(lookup)
    return "".join(pieces)


def _expand_match(rule: NumberRule, match: re.Match[str]) -> str:
    handler = _HANDLERS.get(rule.id)
    if handler is None or rule.leave_as_is:
        # Unknown or "leave as spoken digits" (IDs, calibers) — keep the original span.
        return match.group(0)
    try:
        return handler(match)
    except (ValueError, KeyError, TypeError):
        return match.group(0)


def _replace_first_number(span: str, words: str) -> str:
    return re.sub(r"-?\d+(?:[.,]\d+)?", words, span, count=1)


# ── Fractional quantities and unit agreement ────────────────────────────────

# (nom_sg, gen_sg, nom_pl, gen_pl) per unit; gen_sg follows decimals
# ("дві десятих градуса"), nom_pl/gen_pl follow "з половиною" by the whole part.
_UNIT_FORMS: dict[str, tuple[str, str, str, str]] = {
    "градус": ("градус", "градуса", "градуси", "градусів"),
    "відсоток": ("відсоток", "відсотка", "відсотки", "відсотків"),
    "секунда": ("секунда", "секунди", "секунди", "секунд"),
    "хвилина": ("хвилина", "хвилини", "хвилини", "хвилин"),
    "година": ("година", "години", "години", "годин"),
    "метр": ("метр", "метра", "метри", "метрів"),
    "кілометр": ("кілометр", "кілометра", "кілометри", "кілометрів"),
    "рік": ("рік", "року", "роки", "років"),
    "день": ("день", "дня", "дні", "днів"),
    "тиждень": ("тиждень", "тижня", "тижні", "тижнів"),
    "місяць": ("місяць", "місяця", "місяці", "місяців"),
    "міліметр": ("міліметр", "міліметра", "міліметри", "міліметрів"),
    "сантиметр": ("сантиметр", "сантиметра", "сантиметри", "сантиметрів"),
    "кілограм": ("кілограм", "кілограма", "кілограми", "кілограмів"),
    "кілогерц": ("кілогерц", "кілогерца", "кілогерци", "кілогерців"),
}

# Abbreviations are written out: the model would read «мм» letter by letter.
_UNIT_BY_ABBREVIATION: dict[str, str] = {
    "м": "метр",
    "км": "кілометр",
    "мм": "міліметр",
    "см": "сантиметр",
    "кг": "кілограм",
    "кГц": "кілогерц",
    "год": "година",
    "км/год": "кілометр",
}

_UNIT_GENDER: dict[str, str] = {
    "секунда": "fem",
    "хвилина": "fem",
    "година": "fem",
}

# Ordered prefixes: longer/specific first (кілометр before метр, місяц before м).
_UNIT_KEY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("кілометр", "кілометр"),
    ("км", "кілометр"),
    ("метр", "метр"),
    ("місяц", "місяць"),
    ("градус", "градус"),
    ("відсот", "відсоток"),
    ("секунд", "секунда"),
    ("сек", "секунда"),
    ("хвилин", "хвилина"),
    ("хв", "хвилина"),
    ("годин", "година"),
    ("рок", "рік"),
    ("рік", "рік"),
    ("тижн", "тиждень"),
    ("тиждень", "тиждень"),
    ("дн", "день"),
    ("день", "день"),
    ("м", "метр"),
)

# Full unit words we may rewrite in place (abbreviations м/км/хв/сек stay as-is).
_UNIT_TOKEN_RE = re.compile(
    r"(?i)\b(?:кілометр(?:ів|и|а|у)?|метр(?:ів|и|а|у)?|градус(?:ів|и|а|у)?|"
    r"відсотк(?:ів|и|а|у)|відсоток|секунд(?:и|у|ами)?|хвилин(?:и|у|ами)?|"
    r"годин(?:и|у|ами)?|рок(?:ів|и|у|ом)|тижн(?:ів|і|я)|тиждень|"
    r"місяц(?:ів|і|я|ь)|дн(?:ів|і|я)|день)\b"
)


def _unit_key(token: str) -> str | None:
    t = token.casefold()
    for prefix, key in _UNIT_KEY_PREFIXES:
        if t.startswith(prefix):
            return key
    return None


def _plural_index(n: int) -> int:
    """0 → one (1, 21…), 1 → few (2–4, 22–24…), 2 → many (0, 5–20…)."""
    n = abs(n) % 100
    if 11 <= n <= 14:
        return 2
    n %= 10
    if n == 1:
        return 0
    if 2 <= n <= 4:
        return 1
    return 2


def _quantity_words(
    raw: str, *, gender: str = "masc", case: str = "nom"
) -> tuple[str, str | None, int]:
    """Expand an integer/decimal token to words.

    Returns ``(words, kind, whole)`` where ``kind`` is ``None`` for integers,
    ``"half"`` for X,5 / X.5 ("три з половиною"), and ``"decimal"`` otherwise.
    """
    negative = raw.startswith("-")
    body = raw[1:] if negative else raw
    kind: str | None = None
    if "," in body or "." in body:
        sep = "," if "," in body else "."
        whole_s, frac_s = body.split(sep, 1)
        whole = int(whole_s)
        if frac_s == "5" and whole >= 1:
            words = half_words(whole, gender=gender)
            kind = "half"
        else:
            words = decimal_words(whole, frac_s)
            kind = "decimal"
    else:
        whole = int(body)
        words = cardinal(whole, gender=gender, case=case)
    if negative:
        words = f"мінус {words}"
    return words, kind, whole


def _generated_unit(key: str, kind: str | None, whole: int) -> str:
    """Unit word to emit when the source had only a symbol (%, °)."""
    nom_sg, gen_sg, nom_pl, gen_pl = _UNIT_FORMS[key]
    if kind == "decimal":
        return gen_sg
    one = gen_sg if kind == "half" else nom_sg  # півтора градуса / один градус
    return (one, nom_pl, gen_pl)[_plural_index(whole)]


def _unit_in_words(key: str, kind: str | None, whole: int, case: str) -> str:
    """The unit after a number in ``case``: п'ять міліметрів, до п'яти міліметрів, одну годину."""
    nom_sg, gen_sg, _, gen_pl = _UNIT_FORMS[key]
    one = kind is None and _plural_index(whole) == 0
    if case == "acc" and one and _UNIT_GENDER.get(key) == "fem":
        return nom_sg[:-1] + "у"
    if case in ("nom", "acc"):
        return _generated_unit(key, kind, whole)
    # The other cases are rare after an abbreviation; the genitive covers «до», «близько», «від».
    return gen_sg if one or kind == "decimal" else gen_pl


def _inflect_unit(span: str, *, kind: str, whole: int) -> str:
    """Rewrite the unit word in ``span`` after a fractional quantity."""

    def repl(match: re.Match[str]) -> str:
        key = _unit_key(match.group(0))
        if key is None:
            return match.group(0)
        return _generated_unit(key, kind, whole)

    return _UNIT_TOKEN_RE.sub(repl, span, count=1)


# A date names a day or says when. It names one as a label on its own, after a
# colon or a dash, and after the words below; anywhere else it answers «коли?»
# and stands in the genitive: «з 23 жовтня», «23 жовтня вона була там».
_DATE_NAMED_AFTER = frozenset(
    {
        "на",
        "за",
        "про",
        "через",
        "сьогодні",
        "завтра",
        "вчора",
        "це",
        "от",
        "ось",
        "настає",
        "настане",
        "настало",
        "було",
        "буде",
    }
)
_WORD_BEFORE_COMMA_RE = re.compile(r"([^\W\d_]+),?\s*$")
_MONTH_BY_ABBREVIATION: dict[str, str] = {
    "СІЧ": "січня",
    "ЛЮТ": "лютого",
    "БЕР": "березня",
    "КВІТ": "квітня",
    "ТРАВ": "травня",
    "ЧЕРВ": "червня",
    "ЛИП": "липня",
    "СЕРП": "серпня",
    "ВЕР": "вересня",
    "ЖОВТ": "жовтня",
    "ЛИСТ": "листопада",
    "ГРУД": "грудня",
}


def _date_case(match: re.Match[str]) -> str:
    before = match.string[: match.start()].rstrip()
    after = match.string[match.end() :].lstrip()
    if before and before[-1] in ":—–-":
        return "nom"
    word = _WORD_BEFORE_COMMA_RE.search(before)
    if word and word.group(1).casefold() in _DATE_NAMED_AFTER:
        return "nom"
    opens = not before or before[-1] in '.!?…"«“('
    closes = not after or after[0] in '.!?…"»”)'
    return "nom" if opens and closes else "gen"


def _day_words(day: int, case: str) -> str:
    return ordinal(day, gender="neut", case=case) if 1 <= day <= 31 else cardinal(day)


def _expand_date(match: re.Match[str]) -> str:
    day = _day_words(int(match.group("day")), _date_case(match))
    year_part = f"{year_words(int(match.group('num')), case='gen')} року"
    return f"{day} {match.group('month')} {year_part}{_period_after_abbreviation(match)}"


def _expand_day_month(match: re.Match[str]) -> str:
    case = _date_case(match)
    month = match.group("month") or _MONTH_BY_ABBREVIATION[match.group("abbr")]
    days = _day_words(int(match.group("num")), case)
    if match.group("second"):
        days += f" {match.group('conj')} {_day_words(int(match.group('second')), case)}"
    return f"{days} {month}"


_WORD_BEFORE_RE = re.compile(r"([^\W\d_]+)\s*$")
_YEAR_CASE_BY_WORD: dict[str, str] = {"рік": "nom", "року": "gen", "році": "loc", "роком": "instr"}


def _word_before(match: re.Match[str]) -> str:
    """The word right in front of the match, or '' when something else stands there."""
    word = _WORD_BEFORE_RE.search(match.string[: match.start()])
    return word.group(1) if word else ""


# ── The case of a plain cardinal ─────────────────────────────────────────────
#
# The noun after a number is already written in its case; the numeral has to
# follow. What decides is the word in front: «до п'яти років», «за тисячу
# кришок», «з тридцятьма людьми». An adjective between the two is looked
# through («із перших чотирнадцяти»), and so is an earlier number joined by a
# conjunction («близько восьми чи дев'яти років»).
_GENITIVE_AFTER = frozenset(
    {
        "до",
        "від",
        "без",
        "для",
        "після",
        "близько",
        "біля",
        "коло",
        "серед",
        "проти",
        "щодо",
        "протягом",
        "упродовж",
        "впродовж",
        "крім",
        "окрім",
        "замість",
        "більше",
        "менше",
        "нижче",
        "вище",
        "старше",
        "молодше",
        "межах",
        "віці",
    }
)
_ACCUSATIVE_AFTER = frozenset({"за", "через", "про", "понад"})
_ACCUSATIVE_OR_LOCATIVE_AFTER = frozenset({"у", "в", "на"})
_WITH = frozenset({"з", "із", "зі"})
_LOOKED_THROUGH = frozenset(
    {
        "десь",
        "приблизно",
        "майже",
        "навіть",
        "лише",
        "тільки",
        "ще",
        "рівно",
        "щонайменше",
        "всі",
        "усі",
        "ці",
        "ті",
        "цих",
        "тих",
    }
)
_CONJUNCTIONS = frozenset({"чи", "або", "і", "й", "та"})
_NUMBER_BEFORE_RE = re.compile(r"\d[\d.,]*\s*$")
_WORDS_RE = re.compile(r"[^\W\d_]+")
_NOUN_AFTER_RE = re.compile(r"\s+([^\W\d_]+)")
_VOWELS = "аеєиіїоуюя"
_INSTRUMENTAL_NOUN_ENDINGS = ("ами", "ями", "ьми")
_INSTRUMENTAL_SINGULAR_ENDINGS = ("ою", "ею", "єю", "ом", "ем", "єм")
_LOCATIVE_ENDINGS = ("ах", "ях")


def _governing_word(text: str, start: int) -> str:
    """The word that sets the case of the number at ``start``, or ''."""
    position = start
    for _ in range(5):
        found = _WORD_BEFORE_RE.search(text[:position])
        if found is None:
            return ""
        word = found.group(1).casefold()
        if word in _CONJUNCTIONS:
            earlier = _NUMBER_BEFORE_RE.search(text[: found.start()])
            if earlier is None:
                return word
            position = earlier.start()
        elif word in _LOOKED_THROUGH or (len(word) >= 5 and word.endswith(("их", "іх"))):
            position = found.start()
        else:
            return word
    return ""


def _cardinal_case(match: re.Match[str], *, start: int | None = None) -> str:
    text = match.string
    tail = text[match.end("num") : match.end("num") + 48]
    if tail.startswith(("-", "‑")):
        return "nom"  # the first half of a compound: 200-річний, 2-, 3- і 4-значні
    following = [found.casefold() for found in _WORDS_RE.findall(tail)[:2]]
    # A noun in the instrumental plural leaves the numeral no choice, with or
    # without a preposition: «дванадцятьма блакитними діамантами».
    with_what = bool(following) and (
        following[0].endswith(_INSTRUMENTAL_NOUN_ENDINGS)
        or (
            following[0].endswith(("ими", "іми"))
            and following[-1].endswith(_INSTRUMENTAL_NOUN_ENDINGS)
        )
    )
    if with_what:
        return "ins"
    word = _governing_word(text, match.start("num") if start is None else start)
    if word in _WITH:
        # «з» takes the genitive (з п'яти) unless one thing comes with it (з однією людиною).
        with_one = bool(following) and following[0].endswith(_INSTRUMENTAL_SINGULAR_ENDINGS)
        return "ins" if with_one and _plural_index(int(match.group("num"))) == 0 else "gen"
    if word in _GENITIVE_AFTER:
        return "gen"
    if word in _ACCUSATIVE_AFTER:
        return "acc"
    if word in _ACCUSATIVE_OR_LOCATIVE_AFTER:
        where = any(found.endswith(_LOCATIVE_ENDINGS) for found in following)
        return "loc" if where else "acc"
    return "nom"


def _period_after_abbreviation(match: re.Match[str]) -> str:
    """'.' when the match ended in «р.» and that dot also closed the sentence."""
    if not match.group(0).endswith("."):
        return ""
    rest = match.string[match.end() :].lstrip()
    return "." if not rest or rest[0].isupper() else ""


def _expand_year_with_roku(match: re.Match[str]) -> str:
    span = match.group(0)
    if match.group("decade"):
        return year_words(int(match.group("decade")), case="gen_pl")
    for name in ("loc", "bare"):  # у 2077-му / у 2077: the preposition stays, the year is locative
        if match.group(name):
            prefix = span[: match.start(name) - match.start()]
            return prefix + year_words(int(match.group(name)), case="loc")

    year = int(match.group("num"))
    word = match.group("word")
    if word is None:
        # 'р.' stands for року, or for році after у/в.
        locative = _word_before(match).casefold() in ("у", "в")
        noun = "році" if locative else "року"
        words = year_words(year, case="loc" if locative else "gen")
        return f"{words} {noun}{_period_after_abbreviation(match)}"
    if word.casefold() == "рік" and year < 1000 and _plural_index(year) == 0:
        return f"{cardinal(year)} {word}"  # 101 рік counts years
    return f"{year_words(year, case=_YEAR_CASE_BY_WORD[word.casefold()])} {word}"


def _expand_year_range(match: re.Match[str]) -> str:
    counted = re.match(r"\s+років", match.string[match.end() :], flags=re.IGNORECASE)
    case = "gen" if counted else "nom"
    first, last = int(match.group("a")), int(match.group("num"))
    return f"{year_words(first, case=case)} — {year_words(last, case=case)}"


_CENTURY_CASE: dict[str, str] = {"столітті": "loc", "століттю": "loc", "століттям": "instr"}
_ACCUSATIVE_PREPS = frozenset({"у", "в", "на", "за", "через"})
_CLAUSE_BREAK = frozenset(".!?…:;—–(")


def _expand_century(match: re.Match[str]) -> str:
    word = match.group("word")
    case = _CENTURY_CASE.get(word.casefold())
    if case is None:
        # «століття» is nominative, accusative or genitive. It opens a clause
        # or follows a preposition of direction; anywhere else it is the
        # genitive of «до 24 століття», «переклад "Бгагавад-гіти" 18 століття».
        before = match.string[: match.start()].rstrip()
        opens_clause = not before or before[-1] in _CLAUSE_BREAK
        towards = _word_before(match).casefold() in _ACCUSATIVE_PREPS
        case = "nom" if opens_clause or towards else "gen"
    return f"{ordinal(int(match.group('num')), gender='neut', case=case)} {word}"


_MONTH_BEFORE_RE = re.compile(
    r"(?i)(?:січ|лют|берез|квіт|трав|черв|лип|серп|верес|жовт|листопад|груд)[^\W\d_]*,?\s*$"
)
_YEAR_WORD_AFTER_RE = re.compile(r"(?i)\s+(рік|року|році|роком)\b")
_COUNTED_NOUN_AFTER_RE = re.compile(r"\s+[а-яіїєґ']{3,}")
_SHORT_YEAR_CASE_BY_PREP: dict[str, str] = {
    "у": "loc",
    "в": "loc",
    "з": "gen",
    "із": "gen",
    "зі": "gen",
    "до": "gen",
    "від": "gen",
    "після": "gen",
    "по": "nom",
    "на": "nom",
}


def _expand_short_year(match: re.Match[str]) -> str:
    """``'51`` as a year, or as the plain number it was when the apostrophe is a quote."""
    year = int(match.group("num"))
    before = match.string[: match.start()]
    after = match.string[match.end() :]
    after_month = _MONTH_BEFORE_RE.search(before) is not None
    quoted = after[:1] in ("'", "’") and not after_month  # '20', '41-й'
    suffix = match.group("suf")
    if suffix:
        words = _ordinal_from_suffix(year, suffix.casefold())
        return match.group(0)[0] + words if quoted else words

    year_word = _YEAR_WORD_AFTER_RE.match(after)
    if year_word:
        return ordinal(year, case=_YEAR_CASE_BY_WORD[year_word.group(1).casefold()])
    previous = _word_before(match)
    case = _SHORT_YEAR_CASE_BY_PREP.get(previous.casefold())
    if case:
        return ordinal(year, case=case)
    if after_month:
        return ordinal(year, case="gen")
    if quoted or _COUNTED_NOUN_AFTER_RE.match(after):
        return match.group(0)[0] + cardinal(year)
    if previous.casefold() == "рік" or before.rstrip().endswith(":"):
        return ordinal(year, case="nom")
    # After a name the year belongs to it (Міс Оранж '37 → тридцять сьомого);
    # after anything else it is named (написано '43 → сорок третій).
    return ordinal(year, case="gen" if previous[:1].isupper() else "nom")


def _expand_phone(match: re.Match[str]) -> str:
    return phone_words(match.group("num"))


_CODE_ATOM_RE = re.compile(r"\d+|[A-Za-z]+|[А-ЯІЇЄҐ]+|[-‑/.]")


def _expand_code(match: re.Match[str]) -> str:
    """X6-88 → ікс шість вісімдесят вісім; HDB41-0803.1300 → аш де бе сорок один, нуль вісім…"""
    capitals_only = not any(ch.islower() for ch in match.string)
    words: list[str] = []
    digits_before = 0  # length of the group of digits right before this one
    dotted = False
    for atom in _CODE_ATOM_RE.finditer(match.group("num")):
        piece = atom.group(0)
        if not piece[0].isalnum():
            dotted = piece == "."
            continue
        if piece.isdigit():
            # Two long groups in a row need a pause, and so does a dot between two groups.
            if digits_before and (dotted or max(digits_before, len(piece)) >= 3):
                words[-1] += ","
            words.append(code_number(piece))
            digits_before = len(piece)
        else:
            if len(piece) > 1 and capitals_only and not piece.isascii():
                words.append(piece)  # a short word of a line set in capitals, not an abbreviation
            else:
                words.extend(letter_name(letter) for letter in piece)
            digits_before = 0
        dotted = False
    spoken = " ".join(words)
    if match.group("hash") and not _word_before(match).casefold().startswith("номер"):
        return f"номер {spoken}"
    return spoken


def _expand_word_chain(match: re.Match[str]) -> str:
    return "-".join(cardinal(int(group)) for group in re.split(r"[-‑]", match.group("num")))


def _expand_leading_zero(match: re.Match[str]) -> str:
    return digit_words(match.group("num"))


def _expand_code_word(match: re.Match[str]) -> str:
    head = match.group(0)[: match.start("num") - match.start()]
    return head + digit_words(match.group("num"))


# The hour is an ordinal, so the preposition in front of it sets the case:
# "о 21:00" → о двадцять першій, "з 09.00 до 18.00" → з дев'ятої до вісімнадцятої.
_TIME_CASE_BY_PREP: dict[str, str] = {
    "з": "gen",
    "із": "gen",
    "зі": "gen",
    "від": "gen",
    "до": "gen",
    "після": "gen",
    "близько": "gen",
    "біля": "gen",
    "щодо": "gen",
    "раніше": "gen",
    "пізніше": "gen",
    "о": "loc",
    "об": "loc",
    "на": "acc",
}


def _hour_case(match: re.Match[str]) -> str:
    return _TIME_CASE_BY_PREP.get(_word_before(match).casefold(), "nom")


def _expand_time(match: re.Match[str]) -> str:
    hour = int(match.group("hour"))
    if hour > 24:
        hour %= 24
    # 0:15 is «нульова п'ятнадцять», not «дванадцята».
    hour_words = ordinal(hour, gender="fem", case=_hour_case(match))
    minutes = int(match.group("num"))
    return f"{hour_words} {clock_minutes(minutes)}"


def _expand_military_hours(match: re.Match[str]) -> str:
    def spoken(value: str) -> str:
        hour = ordinal(int(value[:2]), gender="fem", case="gen")
        return f"{hour} {clock_minutes(int(value[2:]))}"

    return f"{spoken(match.group('first'))} до {spoken(match.group('num'))}"


# The noun after the number shows that it is an ordinal, and in which form:
# «на 8 поверсі», «15 числа», «о 8 годині». For «ранку» and «вечора» the hour
# takes its case from the preposition, like a clock time.
_ORDINAL_BEFORE_NOUN: dict[str, tuple[str, str | None]] = {
    "поверсі": ("masc", "loc"),
    "поверху": ("masc", "gen"),
    "поверх": ("masc", "nom"),
    "годині": ("fem", "loc"),
    "числа": ("neut", "gen"),
    "калібру": ("masc", "gen"),
    "ранку": ("fem", None),
    "вечора": ("fem", None),
}


def _expand_ordinal_before_noun(match: re.Match[str]) -> str:
    word = match.group("word")
    gender, case = _ORDINAL_BEFORE_NOUN[word.casefold()]
    if case is None:
        case = _hour_case(match)
    return f"{ordinal(int(match.group('num')), gender=gender, case=case)} {word}"


def _expand_radio_hour(match: re.Match[str]) -> str:
    hour = int(match.group("num"))
    return f"{ordinal(hour, gender='fem', case='nom')} година"


def _expand_percent(match: re.Match[str]) -> str:
    span = match.group(0)
    # «менше 1 відсоток»: a unit left in the nominative keeps the number there too.
    named = span.casefold().endswith(("відсоток", "відсотки"))
    case = "nom" if named else _cardinal_case(match)
    words, kind, whole = _quantity_words(match.group("num"), case=case)
    if "%" in span:
        return f"{words} {_generated_unit('відсоток', kind, whole)}"
    # Keep existing відсотк* word, reinflected after fractions.
    span = _replace_first_number(span, words)
    if kind is not None:
        span = _inflect_unit(span, kind=kind, whole=whole)
    return span


def _expand_caps(match: re.Match[str]) -> str:
    n = int(match.group("num"))
    span = match.group(0)
    words = cardinal(n, gender="fem", case=_cardinal_case(match))  # одна кришка, дві кришки
    return _replace_first_number(span, words)


def _expand_vault(match: re.Match[str]) -> str:
    n = int(match.group("num"))
    span = match.group(0)
    return _replace_first_number(span, cardinal(n))


def _expand_with_unit(match: re.Match[str]) -> str:
    span = match.group(0)
    unit_key = _unit_key(match.group("unit"))
    gender = _UNIT_GENDER.get(unit_key or "", "masc")
    # A measurement unit implies a real quantity, so a dot reads as a decimal
    # too (13.2 години), never as a version/caliber.
    case = _cardinal_case(match)
    if case == "nom" and gender == "fem" and match.group("unit").casefold().endswith("у"):
        case = "acc"  # the unit says it: «тридцять одну годину»
    words, kind, whole = _quantity_words(match.group("num"), gender=gender, case=case)
    key = _UNIT_BY_ABBREVIATION.get(match.group("unit"))
    if key is not None:
        return f"{words} {_unit_in_words(key, kind, whole, case)}"
    span = _replace_first_number(span, words)
    if kind is not None:
        span = _inflect_unit(span, kind=kind, whole=whole)
    return span


def _expand_metric_unit(match: re.Match[str]) -> str:
    unit = match.group("unit")
    key = _UNIT_BY_ABBREVIATION[unit]
    gender = _UNIT_GENDER.get(key, "masc")
    # «9-мм пістолет»: the hyphen makes it an attribute, which no preposition governs.
    attribute = match.group(0)[len(match.group("num"))] in "-‑"
    case = "nom" if attribute else _cardinal_case(match)
    words, kind, whole = _quantity_words(match.group("num"), gender=gender, case=case)
    spoken = f"{words} {_unit_in_words(key, kind, whole, case)}"
    return f"{spoken} на годину" if unit == "км/год" else spoken


def _expand_power(match: re.Match[str]) -> str:
    exponent = ordinal(int(match.group("num")), gender="masc", case="loc")
    return f"{cardinal(int(match.group('base')))} в {exponent} степені"


# Calibres written in fractions of an inch; 5.56 and 7.62 lose their dot in the middle too.
_CALIBRES = frozenset({22, 32, 38, 44, 45, 50, 223, 300, 303, 308, 338, 357, 380, 410, 454, 500})
_SPLIT_CALIBRES = frozenset({"556", "762", "545", "338"})


def _expand_leading_dot(match: re.Match[str]) -> str:
    digits = match.group("num")
    if digits in ("556", "762", "545"):
        return version_words(int(digits[0]), digits[1:])
    if int(digits) in _CALIBRES and not digits.startswith("0"):
        return cardinal(int(digits))
    return decimal_words(0, digits)


def _expand_temperature(match: re.Match[str]) -> str:
    span = match.group(0)
    case = _cardinal_case(match)
    words, kind, whole = _quantity_words(match.group("num"), case=case)
    # Prefer a spoken "градус…" form when only ° was present.
    if "°" in span and not re.search(r"градус", span, re.IGNORECASE):
        scale = {"c": " Цельсія", "с": " Цельсія", "f": " Фаренгейта", "ф": " Фаренгейта"}.get(
            (match.group("scale") or "").casefold(), ""
        )
        return f"{words} {_unit_in_words('градус', kind, whole, case)}{scale}"
    span = _replace_first_number(span, words)
    if kind is not None:
        span = _inflect_unit(span, kind=kind, whole=whole)
    return span


def _expand_deal(match: re.Match[str]) -> str:
    a = int(match.group("a"))
    b = int(match.group("num"))
    return f"{cardinal(a)} на {cardinal(b)}"


def _expand_ratio(match: re.Match[str]) -> str:
    a = int(match.group("a"))
    b = int(match.group("num"))
    return f"{cardinal(a)} на {cardinal(b)}"


def _expand_countdown(match: re.Match[str]) -> str:
    n = int(match.group("num"))
    return f"{cardinal(n)}..."


def _expand_hash(match: re.Match[str]) -> str:
    digits = match.group("num")
    # «№03» keeps its zero: it is how the number is written on the form.
    words = digit_words(digits) if digits.startswith("0") else cardinal(int(digits))
    # «номер #10»: the word is already there.
    if _word_before(match).casefold().startswith("номер"):
        return words
    return f"номер {words}"


# Written ordinal tails → (gender, case). Longer suffixes are preferred in the regex.
# Written ordinal endings → (gender, case). A leading т / ш / г / м of the stem
# is dropped first (5-ту, 1-шу, 2-гий, 7-мого).
_ORDINAL_ENDING: dict[str, tuple[str, str]] = {
    "ого": ("masc", "gen"),
    "го": ("masc", "gen"),
    "ому": ("masc", "loc"),
    "му": ("masc", "loc"),
    "им": ("masc", "instr"),
    "м": ("masc", "instr"),
    "ий": ("masc", "nom"),
    "й": ("masc", "nom"),
    "ої": ("fem", "gen"),
    "ї": ("fem", "gen"),
    "ій": ("fem", "loc"),
    "ою": ("fem", "instr"),
    "а": ("fem", "nom"),
    "я": ("fem", "nom"),
    "у": ("fem", "acc"),
    "ю": ("fem", "acc"),
    "е": ("neut", "nom"),
    "є": ("neut", "nom"),
    "і": ("masc", "nom_pl"),
    "их": ("masc", "gen_pl"),
    "х": ("masc", "gen_pl"),
    "ими": ("masc", "ins_pl"),
}
_STEM_CONSONANTS = "тшгм"
_LOCATIVE_PREPS = frozenset({"на", "у", "в", "о", "об", "при", "по"})


def _expand_hyphen_ordinal(match: re.Match[str]) -> str:
    written = match.group("suf")
    if len(written) == 1 and written.isupper() and any(ch.islower() for ch in match.string):
        # «Рю-де-Сен-Гілен, 33А»: a capital in a line that is not set in capitals is a letter.
        return f"{cardinal(int(match.group('num')))} {letter_name(written)}"
    suffix = written.casefold()
    if suffix == "й" and _word_before(match).casefold() in _LOCATIVE_PREPS:
        # «на 7-й стадії», «на 34-й сторінці»: the noun in -і shows a feminine locative.
        noun = _NOUN_AFTER_RE.match(match.string, match.end())
        if noun and noun.group(1).casefold().endswith(("і", "ї")):
            return ordinal(int(match.group("num")), gender="fem", case="loc")
    return _ordinal_from_suffix(int(match.group("num")), suffix)


def _ordinal_from_suffix(n: int, suf: str) -> str:
    # -ти is always cardinal genitive. -х is cardinal genitive for small counts
    # (2-х, 3-х); larger values read as ordinal genitive plural (15-х → …их),
    # except years which year_with_roku already consumed (1980-х).
    if suf == "ти" or (suf == "х" and n <= 4):
        return cardinal_genitive(n)
    if suf == "ми":
        # Decades are ordinals (між 50-ми і 70-ми); otherwise it is «п'ятьма».
        if n >= 20 and n % 10 == 0:
            return ordinal(n, gender="masc", case="ins_pl")
        return cardinal(n, case="ins")
    ending = suf if suf in _ORDINAL_ENDING else suf.lstrip(_STEM_CONSONANTS)
    gender, case = _ORDINAL_ENDING.get(ending, ("masc", "nom"))
    return ordinal(n, gender=gender, case=case)


def _expand_digit_compound(match: re.Match[str]) -> str:
    word = match.group("word")
    prefix = compound_prefix(int(match.group("num")), before_vowel=word[:1].casefold() in _VOWELS)
    return prefix + word


def _expand_hanging_compound(match: re.Match[str]) -> str:
    return compound_prefix(int(match.group("num"))) + "-"


def _expand_en_ordinal(match: re.Match[str]) -> str:
    return ordinal(int(match.group("num")), gender="masc", case="nom")


def _expand_numeric_range(match: re.Match[str]) -> str:
    a = int(match.group("a"))
    b = int(match.group("num"))
    case = _cardinal_case(match, start=match.start())
    return f"{cardinal(a, case=case)} — {cardinal(b, case=case)}"


def _expand_decimal_or_version(match: re.Match[str]) -> str:
    frac = match.group("num")
    sep = match.group("sep")
    if sep == ",":
        # Comma is always a true decimal: 3,5 → три з половиною; 2,74 → дві цілих … сотих.
        words, _, _ = _quantity_words(f"{match.group('whole')},{frac}")
        return words
    return version_words(int(match.group("whole")), frac)


def _expand_year_bare(match: re.Match[str]) -> str:
    return year_words(int(match.group("num")), case="nom")


def _noun_after(match: re.Match[str]) -> tuple[int, str]:
    """Offset and text of the word right after the number, ('' when there is none)."""
    found = _NOUN_AFTER_RE.match(match.string, match.end("num"))
    return (found.start(1), found.group(1)) if found else (-1, "")


def _gender_and_case(match: re.Match[str]) -> tuple[str, str]:
    """Gender and case for a number that may end in «один» or «два»."""
    case = _cardinal_case(match)
    number = int(match.group("num"))
    lookup = _GENDERS.get()
    if lookup is None or number % 10 not in (1, 2) or number % 100 in (11, 12):
        return "masc", case
    offset, noun = _noun_after(match)
    gender = lookup.at(offset) or "masc"
    if gender == "fem" and case == "nom" and number % 10 == 1 and noun.endswith(("у", "ю")):
        case = "acc"  # the noun says it: «п'ятсот одну справу»
    return gender, case


def _expand_bare(match: re.Match[str]) -> str:
    gender, case = _gender_and_case(match)
    return cardinal(int(match.group("num")), gender=gender, case=case)


_HANDLERS: dict[str, Callable[[re.Match[str]], str]] = {
    # Keys must match NumberRule.id in uk_dialog_number_rules.py.
    "alnum_codename": _expand_code,
    "word_chain": _expand_word_chain,
    "leading_zero": _expand_leading_zero,
    "code_word_number": _expand_code_word,
    "date_day_month_year": _expand_date,
    "date_day_month": _expand_day_month,
    "year_range": _expand_year_range,
    "short_year": _expand_short_year,
    "century": _expand_century,
    "year_with_roku": _expand_year_with_roku,
    "time_hhmm": _expand_time,
    "time_hhmm_dot": _expand_time,
    "military_hours": _expand_military_hours,
    "ordinal_before_noun": _expand_ordinal_before_noun,
    "phone_hyphen": _expand_phone,
    "radio_hour": _expand_radio_hour,
    "percent": _expand_percent,
    "caps_amount": _expand_caps,
    "vault_id": _expand_vault,
    "duration_unit": _expand_with_unit,
    "metric_unit": _expand_metric_unit,
    "power": _expand_power,
    "leading_dot": _expand_leading_dot,
    "distance_unit": _expand_with_unit,
    "temperature": _expand_temperature,
    "deal_split": _expand_deal,
    "ratio_slash": _expand_ratio,
    "countdown": _expand_countdown,
    "hash_id": _expand_hash,
    "hyphen_ordinal": _expand_hyphen_ordinal,
    "digit_compound": _expand_digit_compound,
    "hanging_compound": _expand_hanging_compound,
    "en_ordinal": _expand_en_ordinal,
    "numeric_range": _expand_numeric_range,
    "decimal_or_version": _expand_decimal_or_version,
    "year_bare_fallout": _expand_year_bare,
    "bare_thousands_plus": _expand_bare,
    "bare_int": _expand_bare,
}
