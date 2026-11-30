"""Ukrainian lexical stress marking, shared by dataset prep and synthesis.

Ukrainian stress is lexical: it cannot be derived from spelling, so a TTS model
has to memorise it per word form. s2-pro honours U+0301 (combining acute) in its
input text and ignores the spacing acute U+00B4, which makes explicit marks a
reliable way to fix stress on words the model never learned -- including
domain vocabulary that no audiobook corpus contains.

Marked text only sounds natural once the model has been fine-tuned on marked
transcripts, so training text and synthesis input must be marked identically.
Both paths go through this module for that reason.
"""

from __future__ import annotations

import logging
import re
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fish_studio.config import StressConfig

COMBINING_ACUTE = "\u0301"
_LOGGER = logging.getLogger(__name__)


_UK_VOWELS = "аеєиіїоуюяАЕЄИІЇОУЮЯ"

# ASR / book OCR often drops the Ukrainian apostrophe before jotated vowels.
# The pattern finds the spot at the start of a word; the replacement is the
# matched text with the apostrophe in place. A match is only a candidate: the
# repair is kept when the dictionary knows the repaired word and not the
# written one (see _restore_apostrophes). Order: longer / more specific first.
_APOSTROPHE_FIXES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl)
    for pat, repl in (
        (r"\b(пам)(?=[яюєї])", "пам'"),
        (r"\b(зв)я(?=[зж])", "зв'я"),
        (r"\b(ім)(?=я)", "ім'"),
        (r"\b(кров)(?=ю)", "кров'"),
        (r"\b(м)яс", "м'яс"),
        (r"\b(в)я(?=[зжснлтд])", "в'я"),
        (r"\b(п)ят", "п'ят"),
        (r"\b(об)є", "об'є"),
        (r"\b(під)ї", "під'ї"),
        (r"\b(роз)ї", "роз'ї"),
        (r"\b(з)ї", "з'ї"),
        (r"\b(з)яв", "з'яв"),
        (r"\b(з)єд", "з'єд"),
        (r"\b(б)є", "б'є"),
        (r"\b(в)ю", "в'ю"),
    )
)

_APOSTROPHE_CHARS = {
    "\u2019",  # ’
    "\u2018",  # ‘
    "\u02bc",  # ʼ
    "\uff07",  # ＇
    "`",
}

_WORD_RE = re.compile(
    r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ'’ʼ\u0301-]+",
    re.UNICODE,
)

_cpu_stanza_patched = False

# When the dictionary lists two accents and skip would leave the word bare,
# pick the reading that matches Stanza features. No match → still skip, so a
# rare alternate is not forced the way a lexicon override would force it.
# Values are insert-after indexes used by ukrainian_word_stress.
#
# зв'язок (masc, connections / dating) vs зв'язка (fem, bundle): the
# dictionary puts both stem and ending stress on the same masc tags.
_ZVIAZOK_VS_ZVIAZKA: tuple[tuple[tuple[str, ...], int], ...] = (
    (("Gender=Masc",), 7),  # зв'язку́ / зв'язки́ / зв'язка́ми
    (("Gender=Fem",), 4),  # зв'я́зку / зв'я́зки / зв'я́зками
)

_HOMONYM_ACCENT_BY_FEATS: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
    "зв'язок": ((("Gender=Masc",), 6),),  # зв'язо́к
    "зв'язку": _ZVIAZOK_VS_ZVIAZKA,
    "зв'язком": ((("Gender=Masc",), 7),),  # зв'язко́м
    "зв'язки": _ZVIAZOK_VS_ZVIAZKA,
    "зв'язків": _ZVIAZOK_VS_ZVIAZKA,
    "зв'язкам": _ZVIAZOK_VS_ZVIAZKA,
    "зв'язками": _ZVIAZOK_VS_ZVIAZKA,
    "зв'язках": _ZVIAZOK_VS_ZVIAZKA,
    # Only when the required tag actually separates the two dictionary readings.
    "бути": ((("VerbForm=Inf",), 2),),  # бу́ти, not emphatic бути́
    "піти": ((("VerbForm=Inf",), 4),),  # піти́
    "тікати": ((("VerbForm=Inf",), 4),),  # тіка́ти
    # наси́пати (pf) / насипа́ти (ipf) share the same Inf tags. Stanza also
    # tags почали насипати as Perf, so Aspect cannot separate them.
    "насипати": ((("VerbForm=Inf",), 6),),  # насипа́ти
    "поводилися": ((("Number=Plur",), 4),),  # пово́дилися (behave)
    "поводились": ((("Number=Plur",), 4),),
    # стрільби́ (gen of стрільба́) vs стрі́льби (pl. shooting drills).
    "стрільби": (
        (("Case=Gen", "Number=Sing"), 8),
        (("Number=Plur",), 4),
    ),
    "помилки": (
        (("Number=Plur",), 7),  # помилки́
        (("Case=Gen", "Number=Sing"), 4),  # поми́лки
    ),
    "вислухати": ((("VerbForm=Inf",), 2),),  # ви́слухати
    "вислухали": ((("Number=Plur",), 2),),  # ви́слухали
    "вислухав": ((("Number=Sing",), 2),),
    "вислухала": ((("Number=Sing",), 2),),
    "вислухай": ((("Mood=Imp",), 2),),
    "вислухайте": ((("Mood=Imp",), 2),),
    "послухати": ((("VerbForm=Inf",), 5),),  # послу́хати
    "послухай": ((("Mood=Imp",), 5),),  # послу́хай
    "послухайте": ((("Mood=Imp",), 5),),  # послу́хайте
    "своїм": ((("Case=Ins",), 4),),  # свої́м, not dative сво́їм
    "руці": ((("Case=Dat",), 4), (("Case=Loc",), 4)),  # руці́
    "спокої": ((("Case=Loc",), 3),),  # спо́кої
    "сорок": ((("upos=NUM",), 2),),  # со́рок
    "саме": (
        (("upos=ADV",), 2),  # са́ме «що саме»
        (("upos=PART",), 2),
    ),
    "батьків": (
        (("upos=NOUN",), 6),  # батькі́в
        (("upos=ADJ",), 2),  # ба́тьків
    ),
    "коли": (
        (("upos=ADV",), 4),  # коли́ «when»
        (("upos=CCONJ",), 4),
        (("upos=SCONJ",), 4),
        (("upos=NOUN",), 2),  # ко́ли, gen of ко́ла the drink
    ),
    "яка": (
        (("upos=PRON",), 3),  # яка́
        (("upos=DET",), 3),
        (("upos=NOUN",), 1),  # я́ка, gen/acc of як the animal
    ),
    "яку": (
        (("upos=PRON",), 3),  # яку́
        (("upos=DET",), 3),
        (("upos=NOUN",), 1),  # я́ку, dat/loc of як
    ),
    "зірки": (
        (("Number=Plur",), 5),  # зірки́
        (("Case=Gen", "Number=Sing"), 2),  # зі́рки
    ),
    # птахи́ (pl. of птах) vs пта́хи (gen of пта́ха).
    "птахи": (
        (("Number=Plur",), 5),
        (("Case=Gen", "Number=Sing"), 3),
    ),
    "птахам": ((("Number=Plur",), 5),),  # птаха́м
    "птахами": ((("Number=Plur",), 5),),
    "птахах": ((("Number=Plur",), 5),),
}


def has_stress_marks(text: str) -> bool:
    return COMBINING_ACUTE in text


def strip_stress_marks(text: str) -> str:
    return text.replace(COMBINING_ACUTE, "")


def normalize_uk_text(text: str) -> str:
    """Repair apostrophes and quote variants so dictionary lookup can match."""
    if not text:
        return text
    for ch in _APOSTROPHE_CHARS:
        text = text.replace(ch, "'")
    # Spacing acute after a Ukrainian vowel is a mistaken stress mark; anywhere
    # else (п´ять, L´Insulinde) it stands for an apostrophe.
    text = re.sub(rf"(?<=[{_UK_VOWELS}])\u00b4", COMBINING_ACUTE, text)
    text = text.replace("\u00b4", "'")
    return _restore_apostrophes(text)


@lru_cache(maxsize=1)
def _stress_dictionary():
    """The stress dictionary of ukrainian-word-stress, or None without the package."""
    try:
        from ukrainian_word_stress.stressify_ import _load_dictionary
    except ImportError:
        return None
    return _load_dictionary()


def _dictionary_values(trie, word: str, *, proper: bool = False):
    """Dictionary record for ``word``, the lowercase row first.

    The library looks the token up as written before trying other cases, so a
    capitalised word takes the row of a proper noun whenever one exists: the
    first word of «Мені треба йти» became the place name Ме́ні, «Тобі» То́бі,
    «Чому» Чо́му. A capital letter says where the sentence starts far more often
    than it names something, so the common word is tried first. ``proper`` puts
    the row as written first again, for a token known to be a name: «Київ» must
    not become the genitive of «кий», nor «Бостон» the cloth.
    """
    order = (word, word.lower()) if proper else (word.lower(), word)
    seen: set[str] = set()
    for candidate in (*order, word.title(), word.capitalize()):
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate in trie:
            return trie[candidate]
    return None


_WORD_TAIL_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ'\u0301]*")


def _restore_apostrophes(text: str) -> str:
    """Put back a dropped apostrophe where the dictionary confirms the word.

    Spelling alone cannot tell «пять» (п'ять) from a word that really has no
    apostrophe: the same patterns turned «вюрм» into «в'юрм». The repair is kept
    only when the written word is unknown to the dictionary and the repaired
    one is known.
    """
    trie = _stress_dictionary()
    if trie is None:
        return text

    def known(word: str) -> bool:
        return _dictionary_values(trie, strip_stress_marks(word)) is not None

    for pattern, repl in _APOSTROPHE_FIXES:

        def _sub(match: re.Match[str], *, _at: int = repl.index("'")) -> str:
            found = match.group(0)
            tail = _WORD_TAIL_RE.match(match.string, match.end()).group(0)
            fixed = found[:_at] + "'" + found[_at:]
            if known(found + tail) or not known(fixed + tail):
                return found
            return fixed

        text = pattern.sub(_sub, text)
    return text


def _casefold_key(word: str) -> str:
    return strip_stress_marks(word).replace("\u2019", "'").casefold()


def _match_case(template: str, stressed: str) -> str:
    """Copy capitalisation from ``template`` onto a stressed lexicon form."""
    plain_template = strip_stress_marks(template)
    plain_stressed = strip_stress_marks(stressed)
    if len(plain_template) == len(plain_stressed) and (
        plain_template.casefold() == plain_stressed.casefold()
    ):
        # Same letters: keep the text's own, so a name written with inner
        # capitals (Волт-Тек, ДіМА) is not flattened to the lexicon's lowercase.
        letters = iter(plain_template)
        return "".join(ch if ch == COMBINING_ACUTE else next(letters) for ch in stressed)
    if plain_template.isupper():
        out: list[str] = []
        for ch in stressed:
            out.append(ch.upper() if ch != COMBINING_ACUTE else ch)
        return "".join(out)
    if plain_template[:1].isupper() and plain_template[1:].islower():
        chars = list(stressed)
        for i, ch in enumerate(chars):
            if ch != COMBINING_ACUTE:
                chars[i] = ch.upper()
                break
        return "".join(chars)
    if plain_template == plain_stressed:
        return stressed
    # Fallback: keep lexicon spelling.
    return stressed


@dataclass(frozen=True, slots=True)
class StressVariants:
    """Which accent to keep where the dictionary allows two (``configs/stress_variants.txt``)."""

    forms: dict[str, int]
    """Whole word form → where its mark goes (the library's insert-after index)."""

    beginnings: tuple[tuple[str, int], ...] = ()
    """Beginnings of words, the longest first: «кори́сн*» covers «корисний», «корисна»."""

    def accents(self, word: str) -> list[int]:
        """Preferred places of the mark, the most specific entry first."""
        key = _casefold_key(word)
        found = [self.forms[key]] if key in self.forms else []
        found.extend(
            position for beginning, position in self.beginnings if key.startswith(beginning)
        )
        return found


_NO_VARIANTS = StressVariants({})


@lru_cache(maxsize=8)
def _load_variants(path: str) -> StressVariants:
    """Read the table of preferred accents; a missing file is an empty table."""
    file_path = Path(path)
    if not file_path.is_file():
        return _NO_VARIANTS
    forms: dict[str, int] = {}
    beginnings: dict[str, int] = {}
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entry = line.rstrip("*")
        if entry.count(COMBINING_ACUTE) != 1:
            _LOGGER.warning(
                "stress variants %s:%d: exactly one U+0301 expected, skipped: %s",
                file_path,
                line_no,
                line,
            )
            continue
        target = beginnings if line.endswith("*") else forms
        target[_casefold_key(entry)] = entry.index(COMBINING_ACUTE)
    ordered = tuple(sorted(beginnings.items(), key=lambda item: -len(item[0])))
    return StressVariants(forms, ordered)


# Per call and per thread: the server marks several requests at once.
_VARIANTS: ContextVar[StressVariants] = ContextVar("stress_variants", default=_NO_VARIANTS)
# The usual reading of a heteronym, for when neither Stanza nor a rule has chosen one.
_DEFAULTS: ContextVar[StressVariants] = ContextVar("stress_defaults", default=_NO_VARIANTS)


def _one_accent(word: str, accents: list[int]) -> list[int]:
    """One mark for a word the dictionary stresses two ways: ма́бу́ть → мабу́ть.

    The dictionary lists both accents of a word with a free variant and the
    library writes both, which the model reads as two stresses. The variants
    table says which one to keep; without an entry the dictionary's first stays.
    A hyphenated word keeps a mark on each half, one per half (по-про́сто́му →
    по-просто́му).
    """
    if len(accents) < 2:
        return accents
    kept: list[int] = []
    start = 0
    for part in word.split("-"):
        end = start + len(part)
        inside = [accent for accent in accents if start < accent <= end]
        if len(inside) > 1:
            preferred = (start + position for position in _VARIANTS.get().accents(part))
            inside = [next((accent for accent in preferred if accent in inside), inside[0])]
        kept.extend(inside)
        start = end + 1
    return kept


class _Lexicon(dict):
    """The lexicon's whole words, plus the stems of names: «да́ймонд*» → Да́ймонда, Да́ймонду."""

    stems: tuple[tuple[str, int], ...] = ()
    """(stem, where its mark goes), the longest first."""


# A stem covers its case forms and short derivatives, not every word that starts the same.
_LONGEST_ENDING = 4


@lru_cache(maxsize=8)
def _load_lexicon(path: str) -> dict[str, str]:
    """Map casefolded unstressed form → stressed form (with combining acute)."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}

    lexicon = _Lexicon()
    stems: dict[str, int] = {}
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            source, target = line.split("\t", 1)
            source, target = source.strip(), target.strip()
        else:
            source, target = strip_stress_marks(line), line
        if not source or not target:
            _LOGGER.warning("stress lexicon %s:%d: empty entry, skipped", file_path, line_no)
            continue
        if COMBINING_ACUTE not in target:
            _LOGGER.warning(
                "stress lexicon %s:%d: target has no U+0301, skipped: %s",
                file_path,
                line_no,
                target,
            )
            continue
        if target.endswith("*"):
            stem = target[:-1]
            stems[_casefold_key(stem)] = stem.index(COMBINING_ACUTE)
            continue
        lexicon[_casefold_key(source)] = target
    lexicon.stems = tuple(sorted(stems.items(), key=lambda item: -len(item[0])))
    return lexicon


def _lexicon_form(word: str, lexicon: dict[str, str]) -> str | None:
    hit = lexicon.get(_casefold_key(word))
    if hit is not None:
        return _match_case(word, hit)
    if COMBINING_ACUTE in word or sum(ch in _UK_VOWELS for ch in word) < 2:
        return None
    # A stem marks only a word nothing else has marked: a name in one of its cases.
    key = _casefold_key(word)
    for stem, position in getattr(lexicon, "stems", ()):
        if key.startswith(stem) and len(key) - len(stem) <= _LONGEST_ENDING:
            return word[:position] + COMBINING_ACUTE + word[position:]
    return None


def apply_lexicon(text: str, lexicon: dict[str, str]) -> str:
    """Replace whole words using the stress lexicon (lexicon wins).

    Hyphenated compounds also try each stem, so ``коли́-небудь`` becomes
    ``коли́-не́будь`` from the ``не́будь`` entry without listing every form.
    """
    if not text or not lexicon:
        return text

    def repl(match: re.Match[str]) -> str:
        word = match.group(0)
        hit = _lexicon_form(word, lexicon)
        if hit is not None:
            return hit
        if "-" not in strip_stress_marks(word):
            return word
        parts = word.split("-")
        rewritten = [_lexicon_form(part, lexicon) or part for part in parts]
        if rewritten == parts:
            return word
        return "-".join(rewritten)

    return _WORD_RE.sub(repl, text)


def _install_cpu_stanza_pipeline() -> None:
    """Force Stanza onto CPU so stress marking does not contend for the TTS GPU."""
    global _cpu_stanza_patched
    if _cpu_stanza_patched:
        return

    import ukrainian_word_stress.stressify_ as stressify_mod

    def _create_stanza_pipeline():
        try:
            import stanza
        except ImportError as exc:  # pragma: no cover - import guard mirrored from upstream
            raise RuntimeError(
                "Stanza is required for STRESS_DISAMBIGUATION=stanza. "
                "Install it with: ./run.sh install server"
            ) from exc

        try:
            return stanza.Pipeline(
                "uk",
                processors="tokenize,pos,mwt",
                download_method=stanza.pipeline.core.DownloadMethod.REUSE_RESOURCES,
                logging_level=logging.getLevelName(_LOGGER.getEffectiveLevel()),
                device="cpu",
            )
        except Exception as exc:  # pragma: no cover - upstream init errors
            raise RuntimeError(
                "Failed to initialize the Stanza Ukrainian pipeline on CPU. "
                "Download models with: python -c \"import stanza; stanza.download('uk')\""
            ) from exc

    stressify_mod._create_stanza_pipeline = _create_stanza_pipeline  # type: ignore[attr-defined]
    _cpu_stanza_patched = True


def _preferred_homonym_accent(parse: dict) -> int | None:
    """Accent index when Stanza tags pick one reading, or None to keep skip."""
    word = _casefold_key(str(parse.get("text") or ""))
    rules = _HOMONYM_ACCENT_BY_FEATS.get(word)
    if not rules:
        return None
    feats = str(parse.get("feats") or "")
    feat_list = [part for part in feats.split("|") if part]
    feat_list.append(f"upos={parse.get('upos') or ''}")
    for required, accent in rules:
        if all(tag in feat_list for tag in required):
            return accent
    return None


def _letter_core(token: str) -> tuple[int, str]:
    """``token`` without the non-letters around it, and where the rest starts.

    Stanza keeps some punctuation on the word: «Гаразд..» and «'пані'» arrive as
    one token each, and no dictionary row is spelled that way.
    """
    letters = [index for index, ch in enumerate(token) if ch.isalpha()]
    if not letters:
        return 0, ""
    return letters[0], token[letters[0] : letters[-1] + 1]


_SENTENCE_END = frozenset(".!?…:]")
_OPENING = " \t\r\n\"'«“„(—–-"


def _is_name(parse: dict, text: str, at: int) -> bool:
    """Whether the capitalised token at ``text[at]`` should be read as a proper noun.

    Stanza says so itself (``upos`` PROPN). Without a parse the position has to
    do: a capital in the middle of a sentence names something, the one that
    opens a sentence, or follows a ``[sound tag]``, says nothing.
    """
    if "upos" in parse:
        return parse["upos"] == "PROPN"
    before = text[:at].rstrip(_OPENING)
    return bool(before) and before[-1] not in _SENTENCE_END


@lru_cache(maxsize=8)
def _stressifier(on_ambiguity: str, disambiguation: str, prefer_cpu: bool):
    try:
        from ukrainian_word_stress import StressSymbol, Stressifier
        from ukrainian_word_stress.stressify_ import (
            _accent_positions_from_values,
            _parse_dictionary_value,
        )
    except ImportError as exc:  # pragma: no cover - depends on the install extras
        raise ImportError(
            "ukrainian-word-stress is required for stress marking. "
            "Install it with: ./run.sh install server"
        ) from exc

    class DialogStressifier(Stressifier):
        """The library's stressifier with this module's lookup and homonym table."""

        def _stress_word(self, result, start: int, end: int, parse: dict) -> bool:
            lead, word = _letter_core(parse["text"])
            if not word:
                return False
            proper = word[:1].isupper() and _is_name(parse, result.get_source_text(), start + lead)
            values = _dictionary_values(self.dict, word, proper=proper)
            if values is None:
                return False
            if word != parse["text"]:
                parse = {**parse, "text": word}
            # The Stanza-tagged reading wins even where skip, or a row whose
            # tags happen to match, would settle on the other accent: once the
            # tags single out one row the library never looks at the rest.
            preferred = _preferred_homonym_accent(parse)
            if preferred is not None and 0 < preferred <= len(word):
                accents = [preferred]
            else:
                accents = _one_accent(
                    word, _accent_positions_from_values(values, parse, self.on_ambiguity)
                )
                if not accents:
                    # Skipped as ambiguous: «дякую», «усі», «була». The defaults table
                    # names the reading dialogue nearly always means; it has to be one
                    # of the readings in the row.
                    offered = {
                        accent
                        for _, row_accents in _parse_dictionary_value(values[0])
                        for accent in row_accents
                    }
                    wanted = _DEFAULTS.get().accents(word)
                    accents = next(([accent] for accent in wanted if accent in offered), [])
            if accents:
                at = start + lead
                result.replace(at, at + len(word), self._apply_accent_positions(word, accents))
            return True

    if disambiguation == "stanza" and prefer_cpu:
        _install_cpu_stanza_pipeline()

    return DialogStressifier(
        stress_symbol=StressSymbol.CombiningAcuteAccent,
        on_ambiguity=on_ambiguity,
        disambiguation=disambiguation,
    )


def noun_genders(text: str, config: StressConfig) -> dict[int, str]:
    """Feminine and neuter nouns of ``text`` as Stanza sees them: start offset → gender.

    Number expansion asks this to tell «дві дівчини» from «два роки». Empty when
    stress marking is off or runs without Stanza, so the caller falls back to
    the masculine it always used.
    """
    if not config.enabled:
        return {}
    stressifier = _stressifier(config.on_ambiguity, config.disambiguation, config.prefer_cpu)
    nlp = getattr(stressifier, "nlp", None)
    if nlp is None:
        return {}
    found: dict[int, str] = {}
    for token in nlp(text).iter_tokens():
        parse = token.to_dict()[0]
        if parse.get("upos") != "NOUN":
            continue
        feats = str(parse.get("feats") or "")
        if "Gender=Fem" in feats:
            found[token.start_char] = "fem"
        elif "Gender=Neut" in feats:
            found[token.start_char] = "neut"
    return found


# Stanza often tags the rare reading as the common function-word POS.
_DRINK_BEFORE_KOLI = frozenset(
    {
        "кола",
        "колу",
        "колі",
        "колою",
        "нука",
        "пляшка",
        "пляшки",
        "пляшку",
        "пляшці",
        "пляшкою",
        "пляшок",
        "склянка",
        "склянки",
        "склянку",
        "склянці",
        "склянкою",
        "напій",
        "напою",
        "напої",
        "випий",
        "випити",
        "банка",
        "банки",
        "банку",
    }
)
_YAK_ANIMAL_PREV = frozenset(
    {
        "ріг",
        "роги",
        "рогів",
        "рогами",
        "шерсть",
        "шкура",
        "шкуру",
        "шкури",
        "хутро",
        "стадо",
        "стада",
        "сіно",
        "сіна",
        "яків",
    }
)
_BATKIV_ADJ_NEXT = frozenset(
    {
        "дім",
        "дома",
        "будинок",
        "будинку",
        "голос",
        "голосу",
        "наказ",
        "наказу",
        "кімната",
        "кімнаті",
        "речі",
        "речей",
        "спадок",
        "спадку",
        "брат",
        "брата",
        "ім'я",
        "імені",
        "зброя",
        "зброю",
    }
)
_BUNDLE_PREV = frozenset(
    {
        "дві",
        "два",
        "три",
        "кілька",
        "декілька",
        "розв'яжи",
        "розв'язати",
        "зв'яжи",
        "зв'язати",
    }
)
_BUNDLE_NEXT = frozenset(
    {
        "ключів",
        "ключа",
        "ключі",
        "гранат",
        "гранати",
        "дров",
        "дрова",
        "дротів",
        "дроти",
        "трав",
    }
)
_ZVIAZOK_FEM = {
    "зв'язку": "зв'я́зку",
    "зв'язки": "зв'я́зки",
    "зв'язків": "зв'я́зків",
    "зв'язкам": "зв'я́зкам",
    "зв'язками": "зв'я́зками",
    "зв'язках": "зв'я́зках",
}
_ZVIAZOK_MASC = {
    "зв'язку": "зв'язку́",
    "зв'язки": "зв'язки́",
    "зв'язків": "зв'язкі́в",
    "зв'язкам": "зв'язка́м",
    "зв'язками": "зв'язка́ми",
    "зв'язках": "зв'язка́х",
}
_LOCK_BEFORE_ZAMOK = frozenset(
    {
        "зламати",
        "зламаю",
        "зламаєш",
        "зламає",
        "зламаємо",
        "зламайте",
        "відімкни",
        "відімкнути",
        "відімкну",
        "відчини",
        "відчинити",
        "відчиню",
        "ключ",
        "ключем",
        "ключі",
        "свічка",
    }
)
_CASTLE_BEFORE_ZAMOK = frozenset(
    {
        "відбудовувати",
        "відбудувати",
        "відбити",
        "відіб'ємо",
        "фортеця",
        "фортеці",
    }
)


# After a preposition these pronouns carry the stress on the first syllable: «мене́», but
# «до ме́не», «у те́бе», «для цьо́го», «на чо́му», «до сво́го дому». The dictionary knows
# only the form without a preposition.
_AFTER_PREPOSITION: dict[str, str] = {
    "мене": "ме́не",
    "тебе": "те́бе",
    "себе": "се́бе",
    "того": "то́го",
    "цього": "цьо́го",
    "чого": "чо́го",
    "кого": "ко́го",
    "всього": "всьо́го",
    "усього": "усьо́го",
    "мого": "мо́го",
    "твого": "тво́го",
    "свого": "сво́го",
    "одного": "одно́го",
    "тому": "то́му",
    "цьому": "цьо́му",
    "чому": "чо́му",
    "кому": "ко́му",
    "всьому": "всьо́му",
    "усьому": "усьо́му",
    "одному": "одно́му",
}
_PREPOSITIONS = frozenset(
    {
        "до",
        "від",
        "од",
        "з",
        "із",
        "зі",
        "зо",
        "у",
        "в",
        "уві",
        "на",
        "за",
        "для",
        "без",
        "про",
        "при",
        "по",
        "під",
        "над",
        "перед",
        "переді",
        "між",
        "поміж",
        "через",
        "крізь",
        "повз",
        "біля",
        "коло",
        "проти",
        "навпроти",
        "крім",
        "окрім",
        "серед",
        "посеред",
        "після",
        "замість",
        "щодо",
        "навколо",
        "довкола",
        "попри",
        "понад",
        "заради",
        "задля",
        "завдяки",
        "всупереч",
    }
)
# «Один одного», «один до одного», «одне одному»: the second half of the pair has its
# stress on the first syllable whatever stands between.
_ONE = frozenset({"один", "одна", "одне", "одно", "одні"})
_EACH_OTHER: dict[str, str] = {
    "одного": "о́дного",
    "одному": "о́дному",
    "одним": "о́дним",
    "одну": "о́дну",
    "одній": "о́дній",
}

# «Нічого», «нікого», «ніколи»: (the usual negative, the predicative «there is nothing to»).
# The second reading stands before an infinitive in a clause without «не»: «я нічо́го не
# скажу», «мені ні́чого сказати»; «я ніко́ли не брехав», «мені ні́коли балакати».
_NEGATIVE_PRONOUNS: dict[str, tuple[str, str]] = {
    "нічого": ("нічо́го", "ні́чого"),
    "нікого": ("ніко́го", "ні́кого"),
    "нічим": ("нічи́м", "ні́чим"),
    "нічому": ("нічо́му", "ні́чому"),
    "нікому": ("ніко́му", "ні́кому"),
    "ніколи": ("ніко́ли", "ні́коли"),
    "нікуди": ("ніку́ди", "ні́куди"),
    "ніде": ("ніде́", "ні́де"),
    "ніяк": ("нія́к", "ні́як"),
    "нізвідки": ("нізві́дки", "ні́звідки"),
}
_NEGATION = frozenset({"не", "нема", "немає", "ані"})
# Words that may stand between the two: «нічого більше сказати», «нікому було допомогти».
_BEFORE_INFINITIVE = frozenset(
    {"було", "буде", "мені", "тобі", "нам", "вам", "йому", "їй", "їм", "більше", "тут", "там"}
)
_NOT_INFINITIVES = frozenset({"проти", "навпроти", "супроти", "почасти"})

# «Два ро́ки», «три ро́ки», but «ці роки́».
_COUNT_BEFORE_YEARS = frozenset({"два", "три", "чотири", "обидва", "половиною"})
# After два, три, чотири a noun keeps the stress of its genitive singular, not of its
# plural: «два мі́сяці» (мі́сяця, but «ці місяці́»), «три по́ля», «дві руки́», «два бра́ти».
# The numeral says the gender: «дві пта́шки» is the bird, «два шмато́чки» the piece.
_TWO_TO_FOUR: dict[str, frozenset[str]] = {
    "два": frozenset({"Masc", "Neut"}),
    "обидва": frozenset({"Masc", "Neut"}),
    "дві": frozenset({"Fem"}),
    "обидві": frozenset({"Fem"}),
    "три": frozenset({"Masc", "Neut", "Fem"}),
    "чотири": frozenset({"Masc", "Neut", "Fem"}),
}
# The genitive singular of a masculine noun is spelled otherwise: «місяці» → «місяця».
_MASCULINE_GENITIVE_ENDINGS = {"і": ("я", "ю"), "ї": ("я", "ю"), "и": ("а", "у")}
# «Шко́да» the noun stands after its adjective or before «від»; anywhere else the word is
# «шкода́», a pity.
_BEFORE_HARM = frozenset(
    {
        "супутня",
        "побічна",
        "велика",
        "більша",
        "значна",
        "серйозна",
        "непоправна",
        "жодна",
        "ніяка",
        "завдана",
        "заподіяна",
        "вся",
        "уся",
    }
)
# «Від стра́ху», «без стра́ху», but «у страху́».
_LOCATIVE_BEFORE_FEAR = frozenset({"у", "в", "на", "при"})


# «Сам» is stressed on the ending when it means «by oneself» (вона сама́, його само́го) and
# on the stem when it means «the very» or «the same»: after a demonstrative (та са́ма, того
# са́мого) and after a preposition (до са́мого кінця, у са́мому центрі).
_SELF: dict[str, tuple[str, str]] = {
    "сама": ("сама́", "са́ма"),
    "самі": ("самі́", "са́мі"),
    "саму": ("саму́", "са́му"),
    "самою": ("само́ю", "са́мою"),
    "самої": ("само́ї", "са́мої"),
    "самій": ("самі́й", "са́мій"),
    "самого": ("само́го", "са́мого"),
    "самому": ("само́му", "са́мому"),
    "самим": ("сами́м", "са́мим"),
    "самих": ("сами́х", "са́мих"),
}
_DEMONSTRATIVES = frozenset(
    "той та те ті того тієї тої тому тій ту тим тими тих тією "
    "цей ця це ці цього цієї цьому цій цю цим цими цих цією "
    "такий така таке такі такого такої такому такій таку таким такими таких такою".split()
)
# A demonstrative makes «сам» the word «самий» only when the two agree: «та са́ма», but
# «зроблю це сама́», where «це» is the object and «сама» the speaker herself.
_AGREEING_DEMONSTRATIVES: dict[str, frozenset[str]] = {
    form: frozenset(words.split())
    for form, words in {
        "сама": "та ця така одна",
        "самі": "ті ці такі одні",
        "саму": "ту цю таку одну",
        "самою": "тією тою цією такою однією",
        "самої": "тієї тої цієї такої однієї",
        "самій": "тій цій такій одній",
        "самого": "того цього такого одного",
        "самому": "тому цьому такому одному",
        "самим": "тим цим таким одним",
        "самих": "тих цих таких одних",
    }.items()
}
_ONESELF = frozenset({"себе", "собі", "собою"})
# An extremity after the form makes it the very one: «до са́мого кінця», «на са́му вершину»,
# «це са́ма суть». Read off the words that follow «сам» after a preposition in the corpus.
_EXTREMITIES = frozenset(
    "початку початок кінця кінці кінець кінцю краю краї край низу низ верху верх вершини вершині вершину вершина верхівці верхівки верхівку верхівка центрі центру центр серці серця серце гущу гущі дна дні дно глибин глибини глибину глибина народження дитинства світанку світання ранку межі межу межа кісток кісточок основ основи основа суть сутність точку порога обрію стелі воріт дверей кромки кореня коріння могили вістрі розпалі розквіті епіцентрі нутрощі вуха зав'язку зябра".split()
)


# An imperative that the tagger takes for a noun or a past tense. The imperative is what
# dialogue means unless the words around say otherwise.
# «Поклади́ на стіл», but «величезні по́клади мінералів».
_BEFORE_DEPOSITS = frozenset({"величезні", "великі", "невеликі", "найкращі", "багаті", "значні"})
_DEPOSITS_OF = frozenset(
    {"мінералів", "руди", "заліза", "нефриту", "гелію", "металу", "золота", "корисних"}
)
# Words in the accusative an imperative takes right after it: «посади́ мене», «пощади́ нас».
_OBJECTS = frozenset("мене тебе його її нас вас їх когось щось все усе екіпаж розум".split())
# «Без поща́ди», «жодної поща́ди», «не давати поща́ди», but «пощади́ нас!».
_BEFORE_MERCY = frozenset(
    "без жодної ніякої ні не давати давай дасте даватиму знає знають благати благатиму "
    "благатимуть благає благали просити просять проси чекай чекати буде передбачає".split()
)
# «Я втечу́», «не втечу́», but «планувати вте́чу», «на вте́чу».
_BEFORE_I_RUN = frozenset("я не просто знову взагалі тихенько тоді сам сама вже".split())
# «Іди́ твори́ історію», but «його тво́ри», «цінні тво́ри мистецтва».
_BEFORE_CREATE = frozenset("іди йди ти давай ну тож просто".split())
# «Вдала́, що співчуваю» (pretended), but «вда́ла вилазка» (successful).
_PRETENDED_WHAT = frozenset("що ніби наче мертву непритомну сплячу".split())
# «Бі́гом» is the noun only after a word that governs it: «займатися бі́гом», «за бі́гом».
_BEFORE_RUNNING = frozenset("за з із займатися займаюся займається захоплююся".split())
# «по ві́нця», «через ві́нця», but «до вінця́» (to the altar).
_TO_THE_BRIM = frozenset({"по", "через", "самі"})
# «сморід гни́лі», but «гнилі́ яблука».
_BEFORE_ROT = frozenset("сморід смороду запах запаху запахом шмат від повно".split())
# «на свята́», «ці свята́» are the holidays; «до свя́та» the feast.
_BEFORE_HOLIDAYS = frozenset("на ці ті усі всі різдвяні новорічні наші ваші".split())
# «на по́верх», «цей по́верх», «поверх за поверхом», but «пове́рх броні».
_BEFORE_FLOOR = frozenset(
    "на цей той кожен наступний верхній нижній перший другий третій лише цілий весь".split()
)
# «до ві́дома», «без ві́дома», «з ві́дома».
_BEFORE_KNOWLEDGE = frozenset({"до", "без", "з", "із"})
# «до добра́», «без добра́», «цього добра́», but «до́бра новина».
_BEFORE_GOOD = frozenset(
    "до без заради для від з із цього такого всякого твого мого багато чимало трохи нічого "
    "нема немає".split()
)
# «за сті́йкою», «за барною сті́йкою».
_BEFORE_COUNTER = frozenset({"за", "барною"})
# «Плати́ або йди», but «без пла́ти», «частину пла́ти», «гідної пла́ти».
_BEFORE_PAY = frozenset(
    {"від", "без", "для", "до", "щодо", "замість", "частину", "розмір", "чекаєш", "чекаю", "усі"}
)
# «Спали́ це місце», but «ми спа́ли».
_BURN_WHAT = frozenset(
    "це цей цю ці цих того ту ті їх його її мене все усе моє мої мою свій свою свої".split()
)
# «Назви́ хоч одну причину», but «без на́зви»: the imperative opens its clause.
_BEFORE_IMPERATIVE = frozenset({"і", "й", "та", "то", "ну", "тоді", "просто", "краще", "спершу"})
# «Поділи́ся зі мною», but «куди вони поді́лися?».
_SHARE_WITH = frozenset({"з", "зі", "із", "цим", "тим", "своїм", "своїми", "інформацією"})
# «Склянку води́», but «стічні во́ди», «ці во́ди».
_BEFORE_WATERS = frozenset(
    "стічні ґрунтові підземні територіальні нейтральні прибережні небезпечні відкриті темні "
    "глибокі тихі каламутні благословенні ці ті всі усі такі чужі наші ваші їхні мої твої "
    "свої".split()
)
# «Не маєте пра́ва», «пра́ва рука», but «свої права́», «права́ людини».
_HAVE = frozenset(
    "маю маєш має маємо маєте мають мав мала мали дав дала дали давав немає нема без".split()
)
_RIGHT_SIDE = frozenset({"рука", "нога", "сторона", "частина", "половина"})
# «З ро́ботами», but «над робо́тами».
_BEFORE_WORKS = frozenset({"над", "інженерними", "науковими", "ремонтними", "будівельними"})


# «Якого ху́я», but «ні хуя́», «до хуя́», «на хуя́»; the same for «хера» and «хріна».
_NOTHING_OF: dict[str, tuple[str, str]] = {
    "хуя": ("ху́я", "хуя́"),
    "хера": ("хе́ра", "хера́"),
    "хріна": ("хрі́на", "хріна́"),
}
_BEFORE_NOTHING = frozenset({"ні", "ані", "до", "на", "ніц"})
# «Завали́ пельку!», but «зава́ли на дорозі».
_SHUT_WHAT = frozenset({"пельку", "пащу", "пащеку", "рота", "рот", "пику", "їбало", "вже"})
# «Чо́ртів син», «цей бі́сів парк» (whose), but «до чорті́в», «пилових бісі́в» (of them).
_DEVILS: dict[str, tuple[str, str]] = {
    "чортів": ("чо́ртів", "чорті́в"),
    "бісів": ("бі́сів", "бісі́в"),
}
_BEFORE_MANY = frozenset(
    {"тисяча", "сто", "сотня", "купа", "зграя", "скільки", "багато", "мільйон"}
)


def _vowel_ordinal(word: str, accent: int) -> int:
    """Which vowel of ``word`` a dictionary accent (insert-after index) falls on, from 1."""
    return sum(ch in _UK_VOWELS for ch in word[:accent])


def _mark_vowel(word: str, ordinal: int) -> str:
    seen = 0
    for at, ch in enumerate(word):
        if ch in _UK_VOWELS:
            seen += 1
            if seen == ordinal:
                return word[: at + 1] + COMBINING_ACUTE + word[at + 1 :]
    return word


def _dictionary_rows(trie, word: str) -> list[tuple[list[str], list[int]]]:
    from ukrainian_word_stress.stressify_ import _parse_dictionary_value

    values = _dictionary_values(trie, word)
    return list(_parse_dictionary_value(values[0])) if values else []


def _gender(tags: list[str]) -> str | None:
    return next((tag[7:] for tag in tags if tag.startswith("Gender=")), None)


def _genitive_singular_vowel(trie, plain: str, rows, gender: str) -> int | None:
    """The stressed vowel of the genitive singular of the ``gender`` noun spelled ``plain``
    in the plural, when the dictionary is sure of it."""
    found = {
        _vowel_ordinal(plain, accent)
        for tags, accents in rows
        if "Number=Sing" in tags and "Case=Gen" in tags and _gender(tags) == gender
        for accent in accents
    }
    if not found and gender == "Masc":
        # The genitive singular of a masculine noun is spelled otherwise: «місяці» → «місяця».
        for ending in _MASCULINE_GENITIVE_ENDINGS.get(plain[-1], ()):
            other = plain[:-1] + ending
            for tags, accents in _dictionary_rows(trie, other):
                # A row without tags is the word's only reading.
                if not tags or (
                    "Number=Sing" in tags and "Case=Gen" in tags and _gender(tags) == "Masc"
                ):
                    found.update(_vowel_ordinal(other, accent) for accent in accents)
    return found.pop() if len(found) == 1 else None


@lru_cache(maxsize=4096)
def _counted_form(plain: str, genders: frozenset[str], direct: bool) -> str | None:
    """The noun stressed as after два, три, чотири, or None when the dictionary cannot say.

    ``genders`` are the ones the numeral allows. Every plural of the spelling in those genders
    must point to the same vowel. ``direct`` is false when a word stands between the numeral
    and this one; then a word that can be a verb is left alone («два тижні жили»).
    """
    trie = _stress_dictionary()
    if trie is None or sum(ch in _UK_VOWELS for ch in plain) < 2:
        return None
    rows = _dictionary_rows(trie, plain)
    if any("upos=ADJ" in tags or (not direct and "upos=VERB" in tags) for tags, _ in rows):
        return None
    plurals = {
        _gender(tags)
        for tags, _ in rows
        if "upos=NOUN" in tags
        and "Number=Plur" in tags
        and ("Case=Nom" in tags or "Case=Acc" in tags)
    }
    plurals = {gender for gender in plurals if gender in genders}
    if not plurals:
        return None
    targets = {_genitive_singular_vowel(trie, plain, rows, gender) for gender in plurals}
    offered = {_vowel_ordinal(plain, accent) for _, accents in rows for accent in accents}
    if len(targets) != 1 or len(offered) < 2:
        return None
    target = targets.pop()
    return _mark_vowel(plain, target) if target in offered else None


def _is_dictionary_noun(plain: str) -> bool:
    trie = _stress_dictionary()
    return trie is not None and any(
        "upos=NOUN" in tags for tags, _ in _dictionary_rows(trie, plain)
    )


# Words after which a noun can only be in the genitive: prepositions that take no other case,
# negation and quantity. The genitive plural is spelled otherwise, so a spelling shared by the
# genitive singular and the plural is the genitive singular here: «без брехні́», «до вікна́»,
# «немає війни́», «трохи руди́», «шматок де́рева».
_GENITIVE_BEFORE = frozenset(
    "без біля від од до для після проти крім окрім замість щодо серед посеред навколо довкола "
    "коло поблизу всередині усередині позаду попереду обабіч навпроти "
    "трохи багато мало чимало скільки стільки досить повно обмаль бракує бракувало вистачає "
    "вистачало вистачить нема немає немало жодної жодного ані".split()
)
# «не буде війни́», «не було душі́».
_GENITIVE_AFTER_NOT = frozenset("буде було стало має мав мала мали маю маєш".split())
# Prepositions of the locative; «у/в/на» also take the accusative, so the locative is chosen
# only for a spelling that cannot be an accusative: «у роду́», «в гаю́», «на краю́».
_LOCATIVE_BEFORE = frozenset({"у", "в", "на", "при"})


def _case_rows(plain: str):
    trie = _stress_dictionary()
    if trie is None or sum(ch in _UK_VOWELS for ch in plain) < 2:
        return None
    rows = _dictionary_rows(trie, plain)
    # A noun in every reading but a finite verb form, which cannot follow these words anyway
    # («війни» is also an imperative): «на яку», «до велику», «не має бути» are the pronoun, the
    # adjective, the infinitive.
    if not rows or any(
        "upos=NOUN" not in tags and not ("upos=VERB" in tags and "VerbForm=Inf" not in tags)
        for tags, _ in rows
    ):
        return None
    # Two nouns of different genders share the spelling («шматки» of шматок and шматка): the case
    # does not say which one it is.
    if len({_gender(tags) for tags, _ in rows if "upos=NOUN" in tags}) > 1:
        return None
    offered = {_vowel_ordinal(plain, accent) for _, accents in rows for accent in accents}
    return rows if len(offered) >= 2 else None


# Forms the lexicon fixes against the dictionary («шляху́» in every case): the case rule, which
# runs after the lexicon, must not undo them.
_CASE_RULE_LEAVES = frozenset({"шляху"})


@lru_cache(maxsize=4096)
def _case_form(plain: str, case: str, exclusive: bool) -> str | None:
    """The noun stressed as its singular ``case``, when the dictionary gives one vowel for it.

    ``exclusive``: only when the spelling cannot also be a nominative or accusative.
    """
    rows = _case_rows(plain) if plain not in _CASE_RULE_LEAVES else None
    if rows is None:
        return None
    found = {
        _vowel_ordinal(plain, accent)
        for tags, accents in rows
        if "upos=NOUN" in tags and "Number=Sing" in tags and f"Case={case}" in tags
        for accent in accents
    }
    if len(found) != 1:
        return None
    if exclusive and any("Case=Nom" in tags or "Case=Acc" in tags for tags, _ in rows):
        return None
    return _mark_vowel(plain, found.pop())


def _case_of_place(plains: list[str], beside: list[bool], at: int) -> str | None:
    """The case the words right before the noun require, when they leave only one."""
    if at < 1 or not beside[at - 1]:
        return None
    before = plains[at - 1]
    if before in _GENITIVE_BEFORE:
        return "Gen"
    if before in _GENITIVE_AFTER_NOT and at >= 2 and beside[at - 2] and plains[at - 2] == "не":
        return "Gen"
    if before in _LOCATIVE_BEFORE:
        return "Loc"
    # «у нашому роду́», «в Гнилому Гаю́»: a locative adjective between.
    if (
        at >= 2
        and beside[at - 2]
        and plains[at - 2] in _LOCATIVE_BEFORE
        and before.endswith(("ому", "ім", "ій"))
    ):
        return "Loc"
    return None


def _counted_by_two_to_four(plains: list[str], beside: list[bool], at: int):
    """The genders a numeral 2-4 right before the word allows, and whether it stands right
    before it or before one word agreeing with it («три зламані ребра», «обидва їхні сини»)."""
    if at < 1 or not beside[at - 1]:
        return None
    before = plains[at - 1]
    if before in _TWO_TO_FOUR:
        return _TWO_TO_FOUR[before], True
    if (
        at >= 2
        and beside[at - 2]
        and plains[at - 2] in _TWO_TO_FOUR
        and len(before) >= 3
        and before.endswith(("і", "ї"))
        and not _is_dictionary_noun(before)
    ):
        return _TWO_TO_FOUR[plains[at - 2]], False
    return None


def _looks_like_infinitive(word: str) -> bool:
    return len(word) > 3 and word.endswith(("ти", "тися", "тись")) and word not in _NOT_INFINITIVES


def _nothing_to(plains: list[str], beside: list[bool], at: int) -> bool:
    """Whether the ні-word at ``at`` is the predicative one: «мені ні́чого сказати».

    ``beside[k]`` says that words ``k`` and ``k + 1`` have only spaces between them.
    """
    last = len(plains) - 1
    nxt = at + 1
    if nxt <= last and beside[at] and plains[nxt] in _BEFORE_INFINITIVE:
        nxt += 1
    if nxt > last or not beside[nxt - 1] or not _looks_like_infinitive(plains[nxt]):
        return False
    start = at
    while start > 0 and beside[start - 1]:
        start -= 1
    end = nxt
    while end < last and beside[end]:
        end += 1
    return not any(word in _NEGATION for word in plains[start : end + 1])


def _reaccent_context_homonyms(text: str) -> str:
    """Override Stanza/dict when nearby words pick the rare reading."""
    if not text:
        return text
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return text

    plains = [_casefold_key(match.group(0)) for match in matches]
    # Only spaces between a word and the next one: no comma, no full stop, no quote.
    beside = [
        not text[match.end() : following.start()].strip()
        for match, following in zip(matches, matches[1:], strict=False)
    ]
    out: list[str] = []
    last = 0
    shifted = False  # the word before took its stress from a preposition
    for i, match in enumerate(matches):
        word = match.group(0)
        prev = plains[i - 1].split("-")[-1] if i else ""
        nxt = plains[i + 1].split("-")[0] if i + 1 < len(matches) else ""
        beside_prev = i > 0 and beside[i - 1]
        beside_next = i + 1 < len(matches) and beside[i]
        after_preposition = False

        if "-" in strip_stress_marks(word):
            stems = word.split("-")
            rewritten: list[str] = []
            stem_prev = prev
            for stem in stems:
                plain = _casefold_key(stem)
                if plain == "коли" and stem_prev in _DRINK_BEFORE_KOLI:
                    rewritten.append(_match_case(stem, "ко́ли"))
                else:
                    rewritten.append(stem)
                stem_prev = plain
            word = "-".join(rewritten)

        plain = _casefold_key(word)
        numeral = _counted_by_two_to_four(plains, beside, i)
        counted = _counted_form(plain, *numeral) if numeral else None
        if counted:
            word = _match_case(word, counted)
        elif plain == "коли" and prev in _DRINK_BEFORE_KOLI:
            word = _match_case(word, "ко́ли")
        elif plain in {"яка", "яку"} and prev in _YAK_ANIMAL_PREV:
            word = _match_case(word, "я́ка" if plain == "яка" else "я́ку")
        elif plain == "батьків" and nxt in _BATKIV_ADJ_NEXT:
            word = _match_case(word, "ба́тьків")
        elif plain in _ZVIAZOK_FEM:
            target = (
                _ZVIAZOK_FEM[plain]
                if prev in _BUNDLE_PREV or nxt in _BUNDLE_NEXT
                else _ZVIAZOK_MASC[plain]
            )
            word = _match_case(word, target)
        elif plain == "замок":
            if prev in _LOCK_BEFORE_ZAMOK:
                word = _match_case(word, "замо́к")
            elif prev in _CASTLE_BEFORE_ZAMOK or (
                strip_stress_marks(word)[:1].isupper() and strip_stress_marks(word)[1:].islower()
            ):
                word = _match_case(word, "за́мок")
        elif (
            plain in _EACH_OTHER
            and beside_prev
            and (
                prev in _ONE
                or (prev in _PREPOSITIONS and i > 1 and beside[i - 2] and plains[i - 2] in _ONE)
            )
        ):
            word = _match_case(word, _EACH_OTHER[plain])
        elif (
            plain in _AFTER_PREPOSITION
            and beside_prev
            and (prev in _PREPOSITIONS or (shifted and prev[-3:] == plain[-3:]))
        ):
            # «для всьо́го цьо́го»: a second pronoun in the same case follows the first.
            # «Без ме́не тебе́ б не було» has two that only stand side by side.
            word = _match_case(word, _AFTER_PREPOSITION[plain])
            after_preposition = True
        elif plain in _NEGATIVE_PRONOUNS:
            usual, predicative = _NEGATIVE_PRONOUNS[plain]
            word = _match_case(word, predicative if _nothing_to(plains, beside, i) else usual)
        elif plain == "кому":
            word = _match_case(word, "кому́")
        elif plain == "роки":
            counted = beside_prev and prev in _COUNT_BEFORE_YEARS
            word = _match_case(word, "ро́ки" if counted else "роки́")
        elif plain == "шкода":
            noun = (beside_prev and prev in _BEFORE_HARM) or (beside_next and nxt == "від")
            word = _match_case(word, "шко́да" if noun else "шкода́")
        elif plain in _SELF:
            alone, very = _SELF[plain]
            the_very = (beside_next and nxt in _EXTREMITIES) or (
                beside_prev
                and (
                    prev in _AGREEING_DEMONSTRATIVES[plain]
                    or (prev in _PREPOSITIONS and not (beside_next and nxt in _ONESELF))
                )
            )
            word = _match_case(word, very if the_very else alone)
        elif plain == "прошу":
            # «Про́шу, сідайте» stands alone; «я вас прошу́», «прошу́ тебе» is the verb.
            alone = not beside_prev and not beside_next
            word = _match_case(word, "про́шу" if alone else "прошу́")
        elif plain == "бою":
            word = _match_case(word, "бою́" if beside_prev and prev in ("у", "в") else "бо́ю")
        elif plain == "заклад" and beside_prev and prev == "об":
            word = _match_case(word, "закла́д")  # «б'юся об закла́д»
        elif plain == "поклади":
            noun = (beside_prev and prev in _BEFORE_DEPOSITS) or (
                beside_next and nxt in _DEPOSITS_OF
            )
            word = _match_case(word, "по́клади" if noun else "поклади́")
        elif plain == "плати":
            noun = beside_prev and (prev in _BEFORE_PAY or prev.endswith(("ої", "єї")))
            word = _match_case(word, "пла́ти" if noun else "плати́")
        elif plain == "спали" and beside_next and nxt in _BURN_WHAT:
            word = _match_case(word, "спали́")
        elif plain == "назви":
            # «що не назви́» (you name it) is the imperative too.
            opens = (not beside_prev or prev in _BEFORE_IMPERATIVE) and beside_next
            word = _match_case(
                word, "назви́" if opens or (beside_prev and prev == "не") else "на́зви"
            )
        elif plain == "ловлю":
            # «Ловлю́ сигнал», «ловлю́ себе на тому»; the noun only after a preposition.
            word = _match_case(word, "ло́влю" if beside_prev and prev in _PREPOSITIONS else "ловлю́")
        elif plain == "пощади":
            if (beside_prev and prev in _BEFORE_MERCY) or (beside_next and nxt == "не"):
                word = _match_case(word, "поща́ди")
            elif (beside_next and nxt in _OBJECTS) or (not beside_prev and not beside_next):
                word = _match_case(word, "пощади́")
        elif plain == "посади" and beside_next and nxt in _OBJECTS:
            word = _match_case(word, "посади́")  # «посади́ мене за гашетку»
        elif plain == "розкладу" and (
            (beside_next and nxt in _OBJECTS | {"тобі", "вам", "приманку", "по"})
            or (beside_prev and prev in {"я", "зараз", "давай", "гаразд"})
        ):
            word = _match_case(word, "розкладу́")  # «розкладу́ все по поличках»
        elif plain == "вини" and beside_prev and prev == "не":
            word = _match_case(word, "вини́")  # «не вини́ себе»
        elif plain == "втечу" and beside_prev and prev in _BEFORE_I_RUN:
            word = _match_case(word, "втечу́")
        elif plain == "твори":
            creates = beside_prev and prev in _BEFORE_CREATE
            works = (beside_prev and not creates) or (beside_next and nxt == "мистецтва")
            word = _match_case(word, "тво́ри" if works else "твори́")
        elif plain == "доросла":
            # «доросла́ до», «ще не доросла́», «щойно я доросла́» (grew up), else the adjective.
            grew = (beside_next and nxt == "до") or (
                beside_prev
                and prev in ("не", "я", "щойно")
                and not (beside_next and nxt in ("жінка", "людина", "дівчина", "дівчинка"))
            )
            word = _match_case(word, "доросла́" if grew else "доро́сла")
        elif plain == "бігом":
            noun = beside_prev and prev in _BEFORE_RUNNING
            word = _match_case(word, "бі́гом" if noun else "біго́м")
        elif plain == "вінця" and beside_prev and prev in _TO_THE_BRIM:
            word = _match_case(word, "ві́нця")
        elif (
            plain == "теплі"
            and beside_prev
            and prev in ("у", "в")
            and (not beside_next or nxt in ("й", "і", "та"))
        ):
            # «у теплі́, у безпеці» is the noun; «у те́плі краї» the adjective.
            word = _match_case(word, "теплі́")
        elif plain == "горі" and beside_prev and prev.endswith("ому"):
            word = _match_case(word, "го́рі")  # «у людському го́рі», but «на горі́»
        elif plain == "гнилі" and beside_prev and prev in _BEFORE_ROT:
            word = _match_case(word, "гни́лі")
        elif plain == "свята" and beside_prev and prev in _BEFORE_HOLIDAYS:
            word = _match_case(word, "свята́")
        elif plain == "поверх" and (
            (beside_prev and prev in _BEFORE_FLOOR) or (beside_next and nxt == "за")
        ):
            word = _match_case(word, "по́верх")
        elif plain == "відома" and beside_prev and prev in _BEFORE_KNOWLEDGE:
            word = _match_case(word, "ві́дома")
        elif plain == "добра" and (
            (beside_prev and prev in _BEFORE_GOOD)
            or (
                beside_next
                and nxt in ("і", "й", "та")
                and i + 2 < len(plains)
                and plains[i + 2] == "зла"
            )
        ):
            word = _match_case(word, "добра́")
        elif plain == "стійкою" and beside_prev and prev in _BEFORE_COUNTER:
            word = _match_case(word, "сті́йкою")
        elif plain == "вдала":
            # «Я вдала́, що співчуваю»: a comma may stand before «що».
            pretended = nxt in _PRETENDED_WHAT
            word = _match_case(word, "вдала́" if pretended else "вда́ла")
        elif (
            plain == "поділися"
            and beside_next
            and (nxt in _SHARE_WITH or nxt.endswith(("ими", "ою")))
        ):
            word = _match_case(word, "поділи́ся")
        elif plain == "води":
            waters = beside_prev and prev in _BEFORE_WATERS
            word = _match_case(word, "во́ди" if waters else "води́")
        elif plain == "душі" and beside_prev and prev in ("ані", "ні", "скільки"):
            word = _match_case(word, "душі́")  # «ані душі́»
        elif plain == "права" and (
            (beside_prev and prev in _HAVE)
            or (beside_next and (nxt in _RIGHT_SIDE or _looks_like_infinitive(nxt)))
        ):
            word = _match_case(word, "пра́ва")  # «хто дав тобі пра́ва трощити»
        elif plain == "роботами":
            works = beside_prev and prev in _BEFORE_WORKS
            word = _match_case(word, "робо́тами" if works else "ро́ботами")
        elif plain == "хана":
            khan = beside_prev and (prev in _PREPOSITIONS or prev.endswith("ого"))
            word = _match_case(word, "ха́на" if khan else "хана́")
        elif plain in _NOTHING_OF:
            usual, none = _NOTHING_OF[plain]
            word = _match_case(word, none if beside_prev and prev in _BEFORE_NOTHING else usual)
        elif plain == "завали" and beside_next and nxt in _SHUT_WHAT:
            word = _match_case(word, "завали́")
        elif plain in _DEVILS:
            whose, of_them = _DEVILS[plain]
            counted = beside_prev and (
                prev in _PREPOSITIONS or prev in _BEFORE_MANY or prev.endswith(("их", "іх"))
            )
            word = _match_case(word, whose if beside_next and not counted else of_them)
        elif plain == "страху":
            locative = beside_prev and (prev in _LOCATIVE_BEFORE_FEAR or prev.endswith("ому"))
            word = _match_case(word, "страху́" if locative else "стра́ху")
        elif (case := _case_of_place(plains, beside, i)) and (
            placed := _case_form(plain, case, case == "Loc")
        ):
            word = _match_case(word, placed)
        shifted = after_preposition

        out.append(text[last : match.start()])
        out.append(word)
        last = match.end()
    out.append(text[last:])
    return "".join(out)


def apply_stress_marks(
    text: str,
    *,
    on_ambiguity: str = "skip",
    disambiguation: str = "dictionary",
    lexicon: dict[str, str] | None = None,
    variants: StressVariants | None = None,
    defaults: StressVariants | None = None,
    prefer_cpu: bool = True,
    force: bool = False,
) -> str:
    """Return ``text`` with a combining acute after every stressed vowel.

    Text is normalised (apostrophes) first. Unless ``force`` is set, already-marked
    text is left untouched apart from lexicon overrides, so repeated dataset passes
    stay idempotent. ``lexicon`` is the unambiguous override file
    (``configs/stress_lexicon.txt``); ``variants`` picks the accent of a word the
    dictionary stresses two ways (``configs/stress_variants.txt``), which
    otherwise keeps the first one; ``defaults`` gives a heteronym its usual
    reading when nothing else has chosen (``configs/stress_defaults.txt``),
    which otherwise stays unmarked. ``disambiguation`` defaults to dictionary
    lookup rather than the library's ``auto``: ``auto`` silently switches to
    Stanza when that package happens to be installed, which would make training
    and synthesis mark the same sentence differently.
    """
    if not text.strip():
        return text

    text = normalize_uk_text(text)
    lexicon = lexicon or {}
    if force:
        text = strip_stress_marks(text)
    elif has_stress_marks(text):
        return _reaccent_context_homonyms(apply_lexicon(text, lexicon))

    chosen = _VARIANTS.set(variants or _NO_VARIANTS)
    usual = _DEFAULTS.set(defaults or _NO_VARIANTS)
    try:
        marked = _stressifier(on_ambiguity, disambiguation, prefer_cpu)(text)
    finally:
        _DEFAULTS.reset(usual)
        _VARIANTS.reset(chosen)
    return _reaccent_context_homonyms(apply_lexicon(marked, lexicon))


def stressify(
    text: str,
    config: StressConfig,
    *,
    force: bool = False,
    audio_path: Path | str | None = None,
) -> str:
    """Apply stress marks according to project config, or pass text through.

    When ``audio_path`` is set and ``config.acoustic_fallback`` is enabled, words
    still unmarked after dictionary/Stanza/lexicon are read off the recording by
    forced alignment, and only marked where the verdict is confident.
    Synthesis callers omit ``audio_path``.
    """
    if not config.enabled:
        return text

    lexicon: dict[str, str] = {}
    lexicon_path = (config.lexicon_path or "").strip()
    if lexicon_path:
        lexicon = _load_lexicon(str(Path(lexicon_path).resolve()))
    variants_path = (config.variants_path or "").strip()
    variants = _load_variants(str(Path(variants_path).resolve())) if variants_path else None
    defaults_path = (config.defaults_path or "").strip()
    defaults = _load_variants(str(Path(defaults_path).resolve())) if defaults_path else None

    marked = apply_stress_marks(
        text,
        on_ambiguity=config.on_ambiguity,
        disambiguation=config.disambiguation,
        lexicon=lexicon,
        variants=variants,
        defaults=defaults,
        prefer_cpu=config.prefer_cpu,
        force=force,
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
