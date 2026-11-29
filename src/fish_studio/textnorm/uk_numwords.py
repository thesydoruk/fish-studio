"""Ukrainian number-words used by dialogue TTS normalization.

Covers cardinals and the ordinal genders/cases needed for dates, years, and
clock hours in dialogue lines. Not a general morphological engine.
"""

from __future__ import annotations

import re

_TEENS = (
    "десять",
    "одинадцять",
    "дванадцять",
    "тринадцять",
    "чотирнадцять",
    "п'ятнадцять",
    "шістнадцять",
    "сімнадцять",
    "вісімнадцять",
    "дев'ятнадцять",
)
_TENS = (
    "",
    "",
    "двадцять",
    "тридцять",
    "сорок",
    "п'ятдесят",
    "шістдесят",
    "сімдесят",
    "вісімдесят",
    "дев'яносто",
)
_HUNDREDS = (
    "",
    "сто",
    "двісті",
    "триста",
    "чотириста",
    "п'ятсот",
    "шістсот",
    "сімсот",
    "вісімсот",
    "дев'ятсот",
)

_ORD_MASC_NOM = {
    1: "перший",
    2: "другий",
    3: "третій",
    4: "четвертий",
    5: "п'ятий",
    6: "шостий",
    7: "сьомий",
    8: "восьмий",
    9: "дев'ятий",
    10: "десятий",
    11: "одинадцятий",
    12: "дванадцятий",
    13: "тринадцятий",
    14: "чотирнадцятий",
    15: "п'ятнадцятий",
    16: "шістнадцятий",
    17: "сімнадцятий",
    18: "вісімнадцятий",
    19: "дев'ятнадцятий",
    20: "двадцятий",
    30: "тридцятий",
    40: "сороковий",
    50: "п'ятдесятий",
    60: "шістдесятий",
    70: "сімдесятий",
    80: "вісімдесятий",
    90: "дев'яностий",
}

_ORD_FEM_NOM = {
    1: "перша",
    2: "друга",
    3: "третя",
    4: "четверта",
    5: "п'ята",
    6: "шоста",
    7: "сьома",
    8: "восьма",
    9: "дев'ята",
    10: "десята",
    11: "одинадцята",
    12: "дванадцята",
    13: "тринадцята",
    14: "чотирнадцята",
    15: "п'ятнадцята",
    16: "шістнадцята",
    17: "сімнадцята",
    18: "вісімнадцята",
    19: "дев'ятнадцята",
    20: "двадцята",
    30: "тридцята",
    40: "сорокова",
    50: "п'ятдесята",
    60: "шістдесята",
    70: "сімдесята",
    80: "вісімдесята",
    90: "дев'яноста",
}

_ORD_NEUT_NOM = {
    1: "перше",
    2: "друге",
    3: "третє",
    4: "четверте",
    5: "п'яте",
    6: "шосте",
    7: "сьоме",
    8: "восьме",
    9: "дев'яте",
    10: "десяте",
    11: "одинадцяте",
    12: "дванадцяте",
    13: "тринадцяте",
    14: "чотирнадцяте",
    15: "п'ятнадцяте",
    16: "шістнадцяте",
    17: "сімнадцяте",
    18: "вісімнадцяте",
    19: "дев'ятнадцяте",
    20: "двадцяте",
    30: "тридцяте",
    40: "сорокове",
    50: "п'ятдесяте",
    60: "шістдесяте",
    70: "сімдесяте",
    80: "вісімдесяте",
    90: "дев'яносте",
}

_HUNDRED_ORD_MASC = {
    1: "сотий",
    2: "двохсотий",
    3: "трьохсотий",
    4: "чотирьохсотий",
    5: "п'ятисотий",
    6: "шестисотий",
    7: "семисотий",
    8: "восьмисотий",
    9: "дев'ятисотий",
}


# Round thousands as one word: «у двотисячному році», not «у дві тисячі році».
_THOUSAND_ORD_MASC = {
    1: "тисячний",
    2: "двотисячний",
    3: "тритисячний",
    4: "чотиритисячний",
    5: "п'ятитисячний",
    6: "шеститисячний",
    7: "семитисячний",
    8: "восьмитисячний",
    9: "дев'ятитисячний",
}


_CASE_INDEX = {"nom": 0, "gen": 1, "dat": 2, "acc": 3, "ins": 4, "loc": 5}

# Forms in the order of _CASE_INDEX. The accusative is the inanimate one (equal
# to the nominative); «бачу двох людей» needs the animacy of the noun, which
# nothing here knows.
_ONE_CASES = {
    "masc": ("один", "одного", "одному", "один", "одним", "одному"),
    "fem": ("одна", "однієї", "одній", "одну", "однією", "одній"),
    "neut": ("одне", "одного", "одному", "одне", "одним", "одному"),
}
_TWO_CASES = {
    "masc": ("два", "двох", "двом", "два", "двома", "двох"),
    "fem": ("дві", "двох", "двом", "дві", "двома", "двох"),
}
_ONES_CASES = {
    0: ("нуль", "нуля", "нулю", "нуль", "нулем", "нулі"),
    3: ("три", "трьох", "трьом", "три", "трьома", "трьох"),
    4: ("чотири", "чотирьох", "чотирьом", "чотири", "чотирма", "чотирьох"),
    5: ("п'ять", "п'яти", "п'яти", "п'ять", "п'ятьма", "п'яти"),
    6: ("шість", "шести", "шести", "шість", "шістьма", "шести"),
    7: ("сім", "семи", "семи", "сім", "сьома", "семи"),
    8: ("вісім", "восьми", "восьми", "вісім", "вісьма", "восьми"),
    9: ("дев'ять", "дев'яти", "дев'яти", "дев'ять", "дев'ятьма", "дев'яти"),
}
_FORTY = ("сорок", "сорока", "сорока", "сорок", "сорока", "сорока")
_NINETY = ("дев'яносто", "дев'яноста", "дев'яноста", "дев'яносто", "дев'яноста", "дев'яноста")
_HUNDREDS_CASES = {
    1: ("сто", "ста", "ста", "сто", "ста", "ста"),
    2: ("двісті", "двохсот", "двомстам", "двісті", "двомастами", "двохстах"),
    3: ("триста", "трьохсот", "трьомстам", "триста", "трьомастами", "трьохстах"),
    4: ("чотириста", "чотирьохсот", "чотирьомстам", "чотириста", "чотирмастами", "чотирьохстах"),
    5: ("п'ятсот", "п'ятисот", "п'ятистам", "п'ятсот", "п'ятьмастами", "п'ятистах"),
    6: ("шістсот", "шестисот", "шестистам", "шістсот", "шістьмастами", "шестистах"),
    7: ("сімсот", "семисот", "семистам", "сімсот", "сьомастами", "семистах"),
    8: ("вісімсот", "восьмисот", "восьмистам", "вісімсот", "вісьмастами", "восьмистах"),
    9: ("дев'ятсот", "дев'ятисот", "дев'ятистам", "дев'ятсот", "дев'ятьмастами", "дев'ятистах"),
}
# «десять», «двадцять», «п'ятнадцять» decline alike; «п'ятдесят» … «вісімдесят»
# have no soft sign in the nominative.
_SOFT_ENDINGS = ("ь", "и", "и", "ь", "ьма", "и")
_HARD_ENDINGS = ("", "и", "и", "", "ьма", "и")
# Singular, then plural with the genitive («п'ять тисяч») in the second place.
_THOUSAND_SG = ("тисяча", "тисячі", "тисячі", "тисячу", "тисячею", "тисячі")
_THOUSAND_PL = ("тисячі", "тисяч", "тисячам", "тисячі", "тисячами", "тисячах")
_MILLION_SG = ("мільйон", "мільйона", "мільйону", "мільйон", "мільйоном", "мільйоні")
_MILLION_PL = ("мільйони", "мільйонів", "мільйонам", "мільйони", "мільйонами", "мільйонах")


def _count_class(n: int) -> int:
    """0 → one (1, 21…), 1 → few (2–4, 22–24…), 2 → many (0, 5–20…)."""
    n = abs(n) % 100
    if 11 <= n <= 14:
        return 2
    n %= 10
    if n == 1:
        return 0
    return 1 if 2 <= n <= 4 else 2


def _under_thousand_in(n: int, gender: str, case: int) -> str:
    if n < 0 or n >= 1000:
        raise ValueError(n)
    if n < 10:
        if n == 1:
            return _ONE_CASES[gender][case]
        if n == 2:
            return _TWO_CASES["fem" if gender == "fem" else "masc"][case]
        return _ONES_CASES[n][case]
    if n < 20:
        return _TEENS[n - 10][:-1] + _SOFT_ENDINGS[case]
    if n < 100:
        tens, ones = divmod(n, 10)
        if tens == 4:
            word = _FORTY[case]
        elif tens == 9:
            word = _NINETY[case]
        elif tens < 4:
            word = _TENS[tens][:-1] + _SOFT_ENDINGS[case]
        else:
            word = _TENS[tens] + _HARD_ENDINGS[case]
        return word if ones == 0 else f"{word} {_under_thousand_in(ones, gender, case)}"
    hundreds, rest = divmod(n, 100)
    word = _HUNDREDS_CASES[hundreds][case]
    return word if rest == 0 else f"{word} {_under_thousand_in(rest, gender, case)}"


def _under_thousand(n: int, gender: str) -> str:
    return _under_thousand_in(n, gender, 0)


def _counted(count: int, case: int, singular: tuple[str, ...], plural: tuple[str, ...]) -> str:
    """«тисяча» or «мільйон» after ``count``: дві тисячі, п'ять тисяч, до двох тисяч."""
    kind = _count_class(count)
    if kind == 0:
        return singular[case]
    if case in (0, 3):  # after a numeral in the nominative or accusative
        return plural[0] if kind == 1 else plural[1]
    return plural[case]


def _thousand_word(n: int) -> str:
    return _counted(n, 0, _THOUSAND_SG, _THOUSAND_PL)


def cardinal(n: int, *, gender: str = "masc", case: str = "nom") -> str:
    """Cardinal in ``case``. ``gender`` affects 1 and 2 (and compounds ending in them)."""
    if n < 0:
        return f"мінус {cardinal(-n, gender=gender, case=case)}"
    if n >= 1_000_000_000:
        raise ValueError(n)
    index = _CASE_INDEX[case]
    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1000)
    parts: list[str] = []
    if millions:
        word = _counted(millions, index, _MILLION_SG, _MILLION_PL)
        parts.append(
            word if millions == 1 else f"{_under_thousand_in(millions, 'masc', index)} {word}"
        )
    if thousands:
        word = _counted(thousands, index, _THOUSAND_SG, _THOUSAND_PL)
        # «тисяча кришок», not «одна тисяча кришок».
        parts.append(
            word if thousands == 1 else f"{_under_thousand_in(thousands, 'fem', index)} {word}"
        )
    if units or not parts:
        parts.append(_under_thousand_in(units, gender, index))
    return " ".join(parts)


def _inflect_ordinal_masc(nom: str, case: str) -> str:
    if case == "nom":
        return nom
    if case == "nom_pl":
        if nom.endswith(("ий", "ій")):
            return nom[:-2] + "і"
        return nom
    if nom.endswith("ій"):  # третій
        stem = nom[:-2]
        if case == "gen":
            return stem + "ього"
        if case == "loc":
            return stem + "ьому"
        if case == "instr":
            return stem + "ім"
        if case == "gen_pl":
            return stem + "іх"
        if case == "ins_pl":
            return stem + "іми"
    if nom.endswith("ий"):
        stem = nom[:-2]
        if case == "gen":
            return stem + "ого"
        if case == "loc":
            return stem + "ому"
        if case == "instr":
            return stem + "им"
        if case == "gen_pl":
            return stem + "их"
        if case == "ins_pl":
            return stem + "ими"
    return nom


def _inflect_ordinal_fem(nom: str, case: str) -> str:
    if case == "nom":
        return nom
    if case == "nom_pl":
        if nom.endswith(("а", "я")):
            return nom[:-1] + "і"
        return nom
    if nom.endswith(("я", "а")):
        stem = nom[:-1]
        soft = nom.endswith("я")
        if case == "gen":
            return stem + ("ьої" if soft else "ої")
        if case == "loc":
            return stem + "ій"
        if case == "instr":
            return stem + ("ьою" if soft else "ою")
        if case == "gen_pl":
            return stem + ("іх" if soft else "их")
        if case == "ins_pl":
            return stem + ("іми" if soft else "ими")
    return nom


def _inflect_ordinal_neut(nom: str, case: str) -> str:
    if case == "nom":
        return nom
    if case == "nom_pl":
        if nom.endswith(("е", "є")):
            return nom[:-1] + "і"
        return nom
    if nom.endswith("є"):  # третє
        stem = nom[:-1]
        if case == "gen":
            return stem + "ього"
        if case == "loc":
            return stem + "ьому"
        if case == "instr":
            return stem + "ім"
        if case == "gen_pl":
            return stem + "іх"
        if case == "ins_pl":
            return stem + "іми"
    if nom.endswith("е"):
        stem = nom[:-1]
        if case == "gen":
            return stem + "ого"
        if case == "loc":
            return stem + "ому"
        if case == "instr":
            return stem + "им"
        if case == "gen_pl":
            return stem + "их"
        if case == "ins_pl":
            return stem + "ими"
    return nom


def _gender_table(gender: str) -> dict[int, str]:
    if gender == "fem":
        return _ORD_FEM_NOM
    if gender == "neut":
        return _ORD_NEUT_NOM
    return _ORD_MASC_NOM


def _inflect(nom: str, gender: str, case: str) -> str:
    if case == "acc":
        # «на восьму», «на третю»; a masculine or neuter ordinal looks like the nominative.
        if gender != "fem" or not nom.endswith(("а", "я")):
            return nom
        return nom[:-1] + ("ю" if nom.endswith("я") else "у")
    if gender == "fem":
        return _inflect_ordinal_fem(nom, case)
    if gender == "neut":
        return _inflect_ordinal_neut(nom, case)
    return _inflect_ordinal_masc(nom, case)


def _ordinal_under_hundred(n: int, gender: str, case: str) -> str:
    table = _gender_table(gender)
    if n in table:
        return _inflect(table[n], gender, case)
    if n < 1 or n > 99:
        raise ValueError(n)
    tens, ones = divmod(n, 10)
    return f"{_TENS[tens]} {_inflect(table[ones], gender, case)}"


def _hundred_ord(hundreds: int, gender: str, case: str) -> str:
    base = _HUNDRED_ORD_MASC[hundreds]
    if gender == "fem":
        base = base[:-2] + "а"
    elif gender == "neut":
        base = base[:-2] + "е"
    return _inflect(base, gender, case)


def ordinal(n: int, *, gender: str = "masc", case: str = "nom") -> str:
    """Ordinal in ``gender`` (masc/fem/neut) and ``case`` (nom/gen/loc)."""
    if n == 0:
        zero = {"masc": "нульовий", "fem": "нульова", "neut": "нульове"}[gender]
        return _inflect(zero, gender, case)
    if n < 0:
        return cardinal(n)
    if n < 100:
        return _ordinal_under_hundred(n, gender, case)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        if rest == 0:
            return _hundred_ord(hundreds, gender, case)
        return f"{_HUNDREDS[hundreds]} {_ordinal_under_hundred(rest, gender, case)}"
    thousands, rest = divmod(n, 1000)
    # Years sound more natural as "тисяча дев'ятсот…" than "одна тисяча…".
    if thousands == 1:
        head = "тисяча"
    else:
        head = f"{_under_thousand(thousands, 'fem')} {_thousand_word(thousands)}"
    if rest == 0:
        base = _THOUSAND_ORD_MASC.get(thousands)
        if base is None:
            return head
        if gender == "fem":
            base = base[:-2] + "а"
        elif gender == "neut":
            base = base[:-2] + "е"
        return _inflect(base, gender, case)
    if rest < 100:
        return f"{head} {_ordinal_under_hundred(rest, gender, case)}"
    hundreds, low = divmod(rest, 100)
    if low == 0:
        return f"{head} {_hundred_ord(hundreds, gender, case)}"
    return f"{head} {_HUNDREDS[hundreds]} {_ordinal_under_hundred(low, gender, case)}"


_COMPOUND_ONES = {1: "одно", 2: "дво", 3: "три", 4: "чотири"}
_COMPOUND_ONES_BEFORE_VOWEL = {2: "двох", 3: "трьох", 4: "чотирьох"}


def compound_prefix(n: int, *, before_vowel: bool = False) -> str:
    """A number as the first half of a compound: 20 → «двадцяти» (двадцятирічний).

    The parts stand in the genitive and are written together; 1–4 at the end
    have forms of their own (одно-, дво-, три-, чотири-), which turn into
    двох-, трьох-, чотирьох- before a vowel (двохактний).
    """
    if n <= 0 or n >= 1_000_000:
        raise ValueError(n)
    thousands, rest = divmod(n, 1000)
    parts: list[str] = []
    if thousands:
        parts.append(("" if thousands == 1 else compound_prefix(thousands)) + "тисячо")
    hundreds, low = divmod(rest, 100)
    if hundreds:
        parts.append("сто" if hundreds == 1 else _HUNDREDS_CASES[hundreds][1])
    tens, ones = divmod(low, 10) if low >= 20 else (0, low)
    if tens:
        # «дев'яносторічний» keeps the nominative; the other tens take the genitive.
        parts.append(_NINETY[0] if tens == 9 else _under_thousand_in(tens * 10, "masc", 1))
    if ones:
        last = _COMPOUND_ONES_BEFORE_VOWEL.get(ones) if before_vowel else None
        parts.append(last or _COMPOUND_ONES.get(ones) or _under_thousand_in(ones, "masc", 1))
    return "".join(parts)


def year_words(n: int, *, case: str = "nom") -> str:
    """Year as masculine ordinal phrase."""
    return ordinal(n, gender="masc", case=case)


# Denominator by number of fraction digits: (singular, plural) feminine forms.
_FRACTION_DENOMS: dict[int, tuple[str, str]] = {
    1: ("десята", "десятих"),
    2: ("сота", "сотих"),
    3: ("тисячна", "тисячних"),
    4: ("десятитисячна", "десятитисячних"),
    5: ("стотисячна", "стотисячних"),
    6: ("мільйонна", "мільйонних"),
}


def decimal_words(whole: int, frac: str) -> str:
    """TTS-friendly decimal: ``2,74`` → ``дві цілих сімдесят чотири сотих``."""
    frac = frac or "0"
    num = int(frac)
    denoms = _FRACTION_DENOMS.get(len(frac), _FRACTION_DENOMS[6])
    denom = denoms[0] if num % 10 == 1 and num % 100 != 11 else denoms[1]
    if whole % 10 == 1 and whole % 100 != 11:
        whole_part = f"{cardinal(whole, gender='fem')} ціла"
    elif whole % 10 == 2 and whole % 100 != 12:
        whole_part = f"{cardinal(whole, gender='fem')} цілих"
    else:
        whole_part = f"{cardinal(whole)} цілих"
    return f"{whole_part} {cardinal(num, gender='fem')} {denom}"


def half_words(whole: int, *, gender: str = "masc") -> str:
    """``X,5`` as spoken halves: ``1,5`` → ``півтора``, ``3,5`` → ``три з половиною``."""
    if whole == 1:
        return "півтори" if gender == "fem" else "півтора"
    return f"{cardinal(whole, gender=gender)} з половиною"


def version_words(whole: int, frac: str) -> str:
    """Model/caliber style ``1.0`` / ``5.56`` → ``один нуль`` / ``п'ять п'ятдесят шість``."""
    return f"{cardinal(whole)} {cardinal(int(frac))}"


def phone_words(span: str) -> str:
    """Hyphenated phone groups, digit-by-digit so leading zeros stay audible."""
    spoken = []
    for group in re.split(r"[-–—‑]", span):
        digits = [ch for ch in group if ch.isdigit()]
        if digits:
            spoken.append(" ".join(cardinal(int(ch)) for ch in digits))
    # Comma, not a dash: the groups are pauses, nothing is spoken between them.
    # Single digits (0-0-1) are one group read in a row.
    return (" " if all(" " not in group for group in spoken) else ", ").join(spoken)


def digit_words(digits: str) -> str:
    """Digit by digit: ``485130`` → ``чотири вісім п'ять один три нуль``."""
    return " ".join(cardinal(int(ch)) for ch in digits)


def code_number(digits: str) -> str:
    """A group of digits inside a designation such as X6-88, RC7024 or A-003.

    Up to three digits are a number, four are two pairs (``7024`` → ``сімдесят
    двадцять чотири``), and a leading zero or a longer group is read digit by digit.
    """
    if digits.startswith("0") or len(digits) > 4:
        return digit_words(digits)
    if len(digits) < 4 or digits.endswith("000"):
        return cardinal(int(digits))
    head, tail = digits[:2], digits[2:]
    return f"{cardinal(int(head))} {digit_words(tail) if tail.startswith('0') else cardinal(int(tail))}"


# Latin letters by the names Ukrainian gives them in formulas, chess and callsigns.
_LETTER_NAMES: dict[str, str] = {
    "a": "а",
    "b": "бе",
    "c": "це",
    "d": "де",
    "e": "е",
    "f": "еф",
    "g": "же",
    "h": "аш",
    "i": "і",
    "j": "йот",
    "k": "ка",
    "l": "ель",
    "m": "ем",
    "n": "ен",
    "o": "о",
    "p": "пе",
    "q": "ку",
    "r": "ер",
    "s": "ес",
    "t": "те",
    "u": "у",
    "v": "ве",
    "w": "дубль-ве",
    "x": "ікс",
    "y": "ігрек",
    "z": "зет",
    "а": "а",
    "б": "бе",
    "в": "ве",
    "г": "ге",
    "ґ": "ґе",
    "д": "де",
    "е": "е",
    "є": "є",
    "ж": "же",
    "з": "зе",
    "и": "и",
    "і": "і",
    "ї": "ї",
    "й": "йот",
    "к": "ка",
    "л": "ел",
    "м": "ем",
    "н": "ен",
    "о": "о",
    "п": "пе",
    "р": "ер",
    "с": "ес",
    "т": "те",
    "у": "у",
    "ф": "еф",
    "х": "ха",
    "ц": "це",
    "ч": "че",
    "ш": "ша",
    "щ": "ща",
    "ю": "ю",
    "я": "я",
}


def letter_name(letter: str) -> str:
    """Spoken name of a Latin or Ukrainian letter: ``X`` → ``ікс``, ``H`` → ``аш``, ``Б`` → ``бе``."""
    return _LETTER_NAMES.get(letter.casefold(), letter)


_ROMAN_DIGITS = {"I": 1, "V": 5, "X": 10}


def roman_value(numeral: str) -> int:
    """Value of a Roman numeral written with I, V and X: ``XIV`` → 14."""
    total = 0
    for letter, following in zip(numeral, numeral[1:] + " ", strict=True):
        value = _ROMAN_DIGITS[letter]
        total += -value if _ROMAN_DIGITS.get(following, 0) > value else value
    return total


def clock_minutes(n: int) -> str:
    """Minutes for HH:MM — ``04`` → ``нуль чотири``, ``35`` → ``тридцять п'ять``."""
    if n < 10:
        return f"нуль {cardinal(n)}"
    return cardinal(n)


def cardinal_genitive(n: int) -> str:
    """Genitive cardinal: ``15`` → ``п'ятнадцяти``, ``2`` → ``двох``."""
    return cardinal(n, case="gen")
