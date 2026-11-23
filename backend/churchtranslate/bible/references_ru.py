"""Detect Bible references in Russian speech-recognition text (P12, step RE4).

The pastor speaks Synodal numbers. Forms found in real Russian sermons:
«Евреям 5, 8 -9», «Римлянам 5 ,14», «послание к Римлянам, 5 глава, 14 стих», «Пятая глава, 8 -9 стих» (book from
the previous reference). Also: «Иоанна 3:16», «в 3 главе Евангелия от Иоанна», «Псалом 22», «в 22 псалме»,
«третья книга Царств, 19 глава», «Первое послание к Коринфянам 13», «Бытие 1:1».

Book names are matched by stem, so case endings work («Римлянам», «к Римлянам», «послания к Римлянам»). A reference
always needs a chapter; a book that is also a person's name («Иов», «Иона», «Даниил», «Иуда», «Петра») needs a
reference word («книга», «послание», «глава», «стих») or a verse number, so «Иуда 1 из двенадцати» is not a reference.
A match is kept only if the chapter and verse exist in Synodal numbering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

from churchtranslate.bible.books import BY_CODE
from churchtranslate.bible.versification import VRS_DIR, parse_vrs

_E = r"[а-яё]*"  # any case ending
# (code, stem pattern, is_person_name). Order matters only for overlaps (longest/most specific first).
_BOOKS_RU: list[tuple[str, str, bool]] = [
    ("GEN", rf"быти{_E}", False),
    ("EXO", rf"исход{_E}", False),
    ("LEV", rf"левит{_E}", False),
    ("NUM", r"числ(?:а|ах|ам)|чисел", False),
    ("DEU", rf"второзакони{_E}", False),
    ("JOS", rf"иисус{_E}\s+навин{_E}|навин{_E}", False),
    ("JDG", r"(?:книг[аиеу]\s+)?суд(?:ей|ьи|ьях)", False),
    ("RUT", rf"руф{_E}", True),
    ("EZR", rf"ездр{_E}", True),
    ("NEH", rf"нееми{_E}", True),
    ("EST", rf"есфир{_E}", True),
    ("JOB", rf"иов{_E}", True),
    ("PSA", rf"псал(?:ом|ме|ма|мы|мов|мах|му|тир{_E})", False),
    ("PRO", rf"притч{_E}", False),
    ("ECC", rf"екклесиаст{_E}|экклезиаст{_E}", False),
    ("SNG", rf"песн{_E}\s+песне{_E}", False),
    ("LAM", rf"плач{_E}\s+иереми{_E}", False),
    ("ISA", r"иса(?:ия|ии|ию|ией|йя|йи)", True),
    ("JER", rf"иереми{_E}", True),
    ("EZK", rf"иезекиил{_E}", True),
    ("DAN", rf"даниил{_E}", True),
    ("HOS", r"оси(?:я|и|ю)", True),
    ("JOL", rf"иоил{_E}", True),
    ("AMO", rf"амос{_E}", True),
    ("OBA", rf"авди{_E}", True),
    ("JON", r"ион(?:а|ы|е|у)", True),
    ("MIC", rf"михе{_E}", True),
    ("NAM", rf"наум{_E}", True),
    ("HAB", rf"аввакум{_E}", True),
    ("ZEP", rf"софони{_E}", True),
    ("HAG", rf"агге{_E}", True),
    ("ZEC", rf"захари{_E}", True),
    ("MAL", rf"малахи{_E}", True),
    ("MAT", r"(?:от\s+)?матфе(?:я|ю|е)", True),
    ("MRK", r"(?:от\s+)?марка", True),
    ("LUK", r"(?:от\s+)?луки", True),
    ("ACT", rf"деяни{_E}(?:\s+апостол{_E})?", False),
    ("ROM", rf"римлян{_E}", False),
    ("GAL", rf"галат{_E}", False),
    ("EPH", rf"ефесян{_E}|эфесян{_E}", False),
    ("PHP", rf"филиппий{_E}", False),
    ("COL", rf"колоссян{_E}", False),
    ("TIT", r"тит(?:у|а)", True),
    ("PHM", r"филимон(?:у|а)", True),
    ("HEB", r"евре(?:ям|ев|ях)", False),
    ("JAS", r"иакова|якова|яков", True),  # everyday «Яков» (YouTube ru-sermon-D: «Яков, 1 глава, 12 стих»); a name too
    ("JUD", r"иуд(?:ы|е)", True),
    ("REV", rf"откровени{_E}(?:\s+иоанн{_E})?|апокалипсис{_E}", False),
    ("JHN", r"(?:от\s+)?иоанна", True),
]
# Numbered books: number word/digit before the name. Synodal Царств 1-4 = 1-2 Samuel, 1-2 Kings.
_NUMBERED_RU: list[tuple[str, str]] = [
    # Whisper heard «Первая книга Царь» for «Царств» (YouTube ru-sermon-A, 2026-11-18): only right after «книга»
    ("SA_KI", rf"царств{_E}|(?<=книг[аиеу]\s)цар(?:ь|я|ей)\b"),
    ("CH", rf"паралипоменон{_E}"),
    ("CO", rf"коринфян{_E}"),
    ("TH", rf"фессалоникий{_E}|солунян{_E}"),
    ("TI", rf"тимофе{_E}"),
    ("PE", r"петра"),
    ("JN", r"иоанна"),
]
_NUMBERED_CODES = {
    "SA_KI": {1: "1SA", 2: "2SA", 3: "1KI", 4: "2KI"},
    "CH": {1: "1CH", 2: "2CH"},
    "CO": {1: "1CO", 2: "2CO"},
    "TH": {1: "1TH", 2: "2TH"},
    "TI": {1: "1TI", 2: "2TI"},
    "PE": {1: "1PE", 2: "2PE"},
    "JN": {1: "1JN", 2: "2JN", 3: "3JN"},
}

# Russian numbers (ordinal stems with any ending; cardinals as written by speech recognition).
_ORD_STEMS = [("перв", 1), ("втор", 2), ("трет", 3), ("четвёрт", 4), ("четверт", 4), ("пят", 5), ("шест", 6),
              ("седьм", 7), ("восьм", 8), ("девят", 9), ("десят", 10), ("одиннадцат", 11), ("двенадцат", 12),
              ("тринадцат", 13), ("четырнадцат", 14), ("пятнадцат", 15), ("шестнадцат", 16), ("семнадцат", 17),
              ("восемнадцат", 18), ("девятнадцат", 19), ("двадцат", 20), ("тридцат", 30), ("сороков", 40),
              ("пятидесят", 50), ("шестидесят", 60), ("семидесят", 70), ("восьмидесят", 80), ("девяност", 90),
              ("сот", 100)]  # fmt: skip
_CARD = {"один": 1, "одна": 1, "одного": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трёх": 3, "трех": 3,
         "четыре": 4, "четырёх": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
         "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10, "десяти": 10, "одиннадцать": 11,
         "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
         "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
         "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
         "сто": 100}  # fmt: skip
_ORD_END = r"(?:ый|ой|ий|ая|ое|ье|ья|ей|ую|ого|его|ому|ему|ом|ем|ым|им|ых|их)"
_ORD_WORD = "(?:" + "|".join(sorted((s for s, _ in _ORD_STEMS), key=len, reverse=True)) + ")" + _ORD_END
_CARD_WORD = "(?:" + "|".join(sorted(_CARD, key=len, reverse=True)) + ")"
_TENS_CARD = "(?:двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто)"
# a number: digits (optionally "5-я", "5-й") or one/two number words ("двадцать третий", "сто девятнадцатый")
NUM_RU = rf"(?:\d{{1,3}}(?:\s*-\s*(?:я|й|ой|ая|го|ом|м|е))?|(?:{_TENS_CARD}\s+)?(?:{_ORD_WORD}|{_CARD_WORD}))"
_RANGE_RU = r"(?:\s*[-–—]\s*|\s+(?:по|до|и)\s+)"
_CHAPTER = r"глав(?:а|ы|е|у|ой|ах|ам)"
_VERSE = r"стих(?:и|а|е|у|ом|ов|ах|ам)?"


def number_ru(text: str) -> int | None:
    """'5' / '5-я' -> 5, 'пятая' -> 5, 'двадцать третий' -> 23, 'сто девятнадцатый' -> 119, 'три' -> 3."""
    t = text.lower().strip()
    if m := re.match(r"(\d{1,3})", t):
        return int(m[1])
    total = 0
    for w in t.split():
        if w in _CARD:
            total += _CARD[w]
            continue
        stem = next((n for s, n in sorted(_ORD_STEMS, key=lambda x: -len(x[0])) if w.startswith(s)), None)
        if stem is None:
            return None
        total += stem
    return total or None


@dataclass(frozen=True)
class RuRef:
    """A reference in SYNODAL numbering, as the Russian pastor said it."""

    book: str  # USFM code
    chapter: int
    verse_start: int | None = None
    verse_end: int | None = None
    spoken: str = ""
    relative: bool = False  # «Пятая глава, 8-9 стих» resolved from the previous book

    @property
    def label_ru(self) -> str:
        name = "Псалом" if self.book == "PSA" else BY_CODE[self.book].ru
        if self.verse_start is None:
            return f"{name} {self.chapter}"
        end = f"-{self.verse_end}" if self.verse_end and self.verse_end != self.verse_start else ""
        return f"{name} {self.chapter}:{self.verse_start}{end}"


@lru_cache(maxsize=1)
def _synodal_counts() -> dict[str, list[int]]:
    return parse_vrs(VRS_DIR / "rso.vrs")[0]


def exists_ru(book: str, chapter: int, verse: int | None = None) -> bool:
    counts = _synodal_counts().get(book, [])
    if not 1 <= chapter <= len(counts):
        return False
    return verse is None or 1 <= verse <= counts[chapter - 1]


@lru_cache(maxsize=1)
def _patterns() -> dict[str, re.Pattern[str]]:
    single = "|".join(f"(?P<b_{code}>{pat})" for code, pat, _ in _BOOKS_RU)
    numbered = "|".join(f"(?P<n_{key}>{pat})" for key, pat in _NUMBERED_RU)
    pre = r"(?:(?:в|во|из|от)\s+)?(?:(?P<kw>книг[аиеуой]|послани[еяию]|евангели[еяию]|книге)\s+)?(?:к\s+|от\s+)?"
    book = (
        rf"(?:(?P<bnum>[1-4]|{_ORD_WORD})(?:\s*-?\s*(?:е|я|й|ое|ая))?\s+"
        rf"(?:(?:книг\w*|послани\w*)\s+)?(?:к\s+)?(?:{numbered})|{pre}(?:{single}))"
    )
    ch_x = rf"(?:(?P<ch_a>{NUM_RU})\s+{_CHAPTER}|{_CHAPTER}\s+(?P<ch_b>{NUM_RU}))"
    v_x = (
        rf"(?:(?P<v1_a>{NUM_RU})(?:{_RANGE_RU}(?P<v2_a>{NUM_RU}))?\s+{_VERSE}"
        rf"|{_VERSE}\s+(?P<v1_b>{NUM_RU})(?:{_RANGE_RU}(?P<v2_b>{NUM_RU}))?)"
    )
    sep = r"\s*[,:;.]?\s*"
    return {
        # «Евреям 5, 8 -9» / «Римлянам 5:14» / «Иоанна 3 16» / «Римлянам 5» / «послание к Римлянам, 5 глава, 14 стих»
        "book_first": re.compile(
            rf"\b{book}{sep}(?:{ch_x}|(?P<ch_c>\d{{1,3}})\b)"
            rf"(?:{sep}(?:{v_x}|(?P<v1_c>\d{{1,3}})\b(?:{_RANGE_RU}(?P<v2_c>\d{{1,3}})\b)?))?",
            re.I,
        ),
        # «в пятой главе послания к Римлянам», «5 глава, 14 стих Евангелия от Иоанна»
        "chapter_first": re.compile(rf"\b{ch_x}(?:{sep}{v_x})?{sep}{book}", re.I),
        # «в 22 псалме», «двадцать второй псалом»
        "psalm": re.compile(rf"\b(?P<ch_p>{NUM_RU})\s+псал(?:ом|ме|ма|му)\b", re.I),
        # relative: «Пятая глава, 8 -9 стих», «глава 5», «14 стих», «стихи 8-9»
        "rel_chapter": re.compile(rf"\b{ch_x}(?:{sep}{v_x})?", re.I),
        "rel_verse": re.compile(rf"\b{v_x}", re.I),
        # a book named with no chapter: «по второму посланию Петра», «книга Исход» (needs a number or a book word)
        "book_only": re.compile(rf"\b{book}(?![а-яё])", re.I),
    }


def _book_of(m: re.Match[str]) -> tuple[str | None, bool]:
    """(code, is_person_name) of the matched book."""
    gd = m.groupdict()
    for code, _pat, person in _BOOKS_RU:
        if gd.get(f"b_{code}"):
            return code, person
    for key, _pat in _NUMBERED_RU:
        if gd.get(f"n_{key}"):
            n = number_ru(gd["bnum"] or "")
            return _NUMBERED_CODES[key].get(n or 0), False
    return None, False


def _first(gd: dict[str, str | None], *names: str) -> int | None:
    for n in names:
        if gd.get(n):
            return number_ru(gd[n] or "")
    return None


def _make(book: str, ch: int | None, v1: int | None, v2: int | None, spoken: str) -> RuRef | None:
    if ch is None or not exists_ru(book, ch):
        return None
    if v1 is not None and not exists_ru(book, ch, v1):
        return None
    if v2 is not None and (v1 is None or v2 <= v1 or not exists_ru(book, ch, v2)):
        v2 = None
    return RuRef(book, ch, v1, v2 or v1, spoken.strip(" ,.;:"))


def _find(text: str) -> list[tuple[int, int, RuRef]]:
    p = _patterns()
    found: list[tuple[int, int, RuRef]] = []

    def overlaps(s: int, e: int) -> bool:
        return any(s < fe and e > fs for fs, fe, _ in found)

    for name in ("chapter_first", "book_first"):
        for m in p[name].finditer(text):
            if overlaps(m.start(), m.end()):
                continue
            code, person = _book_of(m)
            if code is None:
                continue
            gd = m.groupdict()
            ch = _first(gd, "ch_a", "ch_b", "ch_c")
            v1, v2 = _first(gd, "v1_a", "v1_b", "v1_c"), _first(gd, "v2_a", "v2_b", "v2_c")
            worded = bool(gd.get("ch_a") or gd.get("ch_b") or gd.get("kw"))
            if person and not worded and v1 is None:
                continue  # «Иуда 1 из двенадцати»: a name and a number, not a reference
            if not worded and gd.get("ch_c") is None:
                continue
            if _PLURAL_CHAPTERS.search(m.group()):
                continue
            if (ref := _make(code, ch, v1, v2, m.group())) is not None:
                found.append((m.start(), m.end(), ref))
    for m in p["psalm"].finditer(text):
        if not overlaps(m.start(), m.end()) and (ref := _make("PSA", number_ru(m["ch_p"]), None, None, m.group())):
            found.append((m.start(), m.end(), ref))
    return sorted(found, key=lambda f: f[0])


def find_references_ru(text: str) -> list[RuRef]:
    """Explicit references (with a book name), in order of appearance."""
    return [r for _, _, r in _find(text)]


_PLURAL_CHAPTERS = re.compile(r"\d+\s*-\s*е\s+глав", re.I)  # «эти 50-е главы» = "the chapters in the 50s"
# «послание к Кремлянам, 5 глава»: a book word followed by a name we don't know (misheard) — never guess the book
_UNKNOWN_BOOK = re.compile(
    r"(?:послани|книг|евангели)[а-яё]*\s+(?:пророка\s+)?(?:к\s+|от\s+)?[а-яё]+\s*[,.]?\s*$", re.I
)
RELATIVE_CHAPTER_THOUGHTS = 3  # a chapter without a book uses the last book only if it was named this recently


class RuReferenceTracker:
    """Per-session state: «Пятая глава, 8 -9 стих» and «14 стих» use the book (and chapter) named last.

    A book named with no chapter («по второму посланию Петра.» … «Мы все еще на второй главе.» … «В 10 стихе»: church
    recording Untitled3, 2 Peter 2:10 was missed) is remembered for RELATIVE_CHAPTER_THOUGHTS thoughts: a chapter
    said without a book in that time belongs to it. Only with a number or a book word («послание», «книга»), so a
    bare «исход» (outcome) or a person's name never counts.

    A different chapter without a book («это 9 глава 6 стих») is resolved only within RELATIVE_CHAPTER_THOUGHTS
    thoughts of the last named book, and is marked relative: the pastor may have switched books without saying so
    (real sermon: Isaiah 9:6 right after Jeremiah 23:5), so the translator uses its text only if his words match."""

    def __init__(self) -> None:
        self.last: RuRef | None = None
        self._since_named = 99
        self.book_only: str | None = None  # a book named without a chapter, newer than `last`

    def scan(self, text: str) -> list[RuRef]:
        p = _patterns()
        self._since_named += 1
        explicit = _find(text)
        taken = [(s, e) for s, e, _ in explicit]
        events: list[tuple[int, RuRef | re.Match[str]]] = [(s, r) for s, _e, r in explicit]
        for name in ("rel_chapter", "rel_verse"):
            for m in p[name].finditer(text):
                if not any(m.start() < e and m.end() > s for s, e in taken):
                    events.append((m.start(), m))
                    taken.append((m.start(), m.end()))
        for m in p["book_only"].finditer(text):
            if (m["kw"] or m["bnum"]) and not any(m.start() < e and m.end() > s for s, e in taken):
                events.append((m.start(), m))
        out: list[RuRef] = []
        for _pos, ev in sorted(events, key=lambda e: e[0]):
            if isinstance(ev, RuRef):
                new: RuRef | None = ev
                self._since_named, self.book_only = 0, None
            elif ev.re is p["book_only"]:
                code, _person = _book_of(ev)
                if code is not None:
                    self.book_only, self._since_named = code, 0
                continue
            else:
                new = self._resolve(ev, text)
            if new is not None:
                self.last = new
                out.append(new)
        return out

    def _resolve(self, m: re.Match[str], text: str) -> RuRef | None:
        if _PLURAL_CHAPTERS.match(m.group()) or _UNKNOWN_BOOK.search(text[: m.start()]):
            return None
        gd = m.groupdict()
        v1, v2 = _first(gd, "v1_a", "v1_b"), _first(gd, "v2_a", "v2_b")
        ch = _first(gd, "ch_a", "ch_b")
        if self.book_only is not None and ch is not None and self._since_named <= RELATIVE_CHAPTER_THOUGHTS:
            made = _make(self.book_only, ch, v1, v2, m.group())  # «второму посланию Петра» … «второй главе»
            if made is not None:
                self.book_only = None
                return replace(made, relative=True)
        last = self.last
        if last is None:
            return None
        if ch is not None and ch != last.chapter and self._since_named > RELATIVE_CHAPTER_THOUGHTS:
            return None
        made = _make(last.book, ch if ch is not None else last.chapter, v1, v2, m.group())
        return replace(made, relative=True) if made else None
