"""Detect Bible references in English speech-recognition text (B3).

Handles written and spoken forms: "John 3:16", "1 Corinthians 13:4-7", "Romans chapter 8
verse 28", "John three sixteen", "the third chapter of John", "the 23rd Psalm", and,
through ReferenceTracker, follow-ups like "verse 17" or "the next verse" that rely on the
previous reference. A match is kept only if the chapter and verse exist in English
numbering, so "Mark 50" or "John 3:99" are not references.

Book names that are also everyday words or first names ("Mark", "Job", "Acts", "James")
need a number after them; written abbreviations ("Rom", "Dan") need chapter:verse digits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

from churchtranslate.bible.books import BOOKS, BY_CODE, english_names
from churchtranslate.bible.versification import VRS_DIR, parse_vrs

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]  # fmt: skip
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD_UNITS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
              "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
              "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19}  # fmt: skip
_ORD_TENS = {"twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70,
             "eightieth": 80, "ninetieth": 90}  # fmt: skip

_U = "|".join(sorted(_UNITS[1:], key=len, reverse=True))
_T = "|".join(t for t in _TENS if t)
_WORD_99 = rf"(?:(?:{_T})(?:[- ](?:{'|'.join(_UNITS[1:10])}))?|{_U})"
NUM_WORDS = rf"(?:one hundred(?:(?: and)? {_WORD_99})?|{_WORD_99})"
NUM = rf"(?:\d{{1,3}}|{NUM_WORDS})"
_OU = "|".join(sorted(_ORD_UNITS, key=len, reverse=True))
_OT = "|".join(_ORD_TENS)
ORD_WORDS = rf"(?:(?:one hundred(?: and)? )?(?:(?:{_T})[- ](?:{_OU})|{_OT}|{_OU})|(?:one )?hundredth)"
ORD = rf"(?:\d{{1,3}}(?:st|nd|rd|th)|{ORD_WORDS})"
_RANGE = r"(?:-|–|—|to|through|thru|and)"
_ORDINAL_WORDS = ("first ", "second ", "third ")  # "first Corinthians" is often not capitalized


def word_number(text: str) -> int | None:
    """'23' -> 23, 'twenty-three' -> 23, 'one hundred and nineteen' -> 119, '3rd'/'third' -> 3."""
    t = text.lower().strip().replace("-", " ")
    if m := re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", t):
        return int(m[1])
    total = 0
    words = [w for w in t.split() if w != "and"]
    if words[:1] == ["one"] and words[1:2] in (["hundred"], ["hundredth"]):
        total, words = 100, words[2:]
    elif words[:1] == ["hundredth"]:
        return 100
    for w in words:
        if w in _UNITS:
            total += _UNITS.index(w)
        elif w in _TENS:
            total += _TENS.index(w) * 10
        elif w in _ORD_UNITS:
            total += _ORD_UNITS[w]
        elif w in _ORD_TENS:
            total += _ORD_TENS[w]
        else:
            return None
    return total or None


@dataclass(frozen=True)
class ScriptureRef:
    """A reference in ENGLISH numbering, as spoken."""

    book: str  # USFM code
    chapter: int
    verse_start: int | None = None
    verse_end: int | None = None
    spoken: str = ""
    relative: bool = False  # "verse 17" resolved from the previous reference

    @property
    def label(self) -> str:
        name = BY_CODE[self.book].en
        if self.book == "PSA":
            name = "Psalm"
        if self.verse_start is None:
            return f"{name} {self.chapter}"
        end = f"-{self.verse_end}" if self.verse_end and self.verse_end != self.verse_start else ""
        return f"{name} {self.chapter}:{self.verse_start}{end}"


@lru_cache(maxsize=1)
def _english_counts() -> dict[str, list[int]]:
    return parse_vrs(VRS_DIR / "eng.vrs")[0]


def exists(book: str, chapter: int, verse: int | None = None) -> bool:
    counts = _english_counts().get(book, [])
    if not 1 <= chapter <= len(counts):
        return False
    return verse is None or 1 <= verse <= counts[chapter - 1]


def _alt(names: list[str]) -> str:
    return "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in sorted(names, key=len, reverse=True))


@lru_cache(maxsize=1)
def _patterns() -> tuple[dict[str, str], re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    lookup: dict[str, str] = {}
    full: list[str] = []
    abbr: list[str] = []
    for b in BOOKS:
        for name, is_abbr in english_names(b):
            lookup[name] = b.code
            (abbr if is_abbr else full).append(name)
    book = _alt(full)
    verse_part = rf"(?:\s*:\s*|\s*,?\s+(?:verses?|vv?\.)\s+|\s+(?=(?:{NUM_WORDS})\b)|\s*,?\s+(?=\d)|\s*,\s*(?=\d))"
    a = re.compile(
        rf"\b(?:the\s+book\s+of\s+)?(?P<book>{book})\.?\s*,?\s+(?:chapter\s+)?(?P<ch>{NUM})\b"
        rf"(?:{verse_part}(?P<v1>{NUM})\b(?:\s*{_RANGE}\s*(?P<v2>{NUM})\b)?)?",
        re.I,
    )
    b_ = re.compile(
        rf"\b(?:(?:the\s+)?(?P<ord>{ORD})\s+chapter|chapter\s+(?P<ch>{NUM}))\s+of\s+(?:the\s+book\s+of\s+)?"
        rf"(?P<book>{book})\b(?:\s*,?\s+verses?\s+(?P<v1>{NUM})\b(?:\s*{_RANGE}\s*(?P<v2>{NUM})\b)?)?",
        re.I,
    )
    c = re.compile(
        rf"\b(?P<book>{_alt(abbr)})\.?\s+(?P<ch>\d{{1,3}})\s*:\s*(?P<v1>\d{{1,3}})(?:\s*[-–]\s*(?P<v2>\d{{1,3}}))?\b",
        re.I,
    )
    d = re.compile(rf"\bthe\s+(?P<ord>{ORD})\s+psalm\b", re.I)
    return lookup, a, b_, c, d


def _book_code(name: str, lookup: dict[str, str]) -> str:
    return lookup[re.sub(r"\s+", " ", name.lower())]


def _make(book: str, ch: int | None, v1: int | None, v2: int | None, spoken: str) -> ScriptureRef | None:
    if ch is None or not exists(book, ch):
        return None
    if v1 is not None and not exists(book, ch, v1):
        return None
    if v2 is not None and (v1 is None or v2 <= v1 or not exists(book, ch, v2)):
        v2 = None  # "verse 5 and 6" ok; "verse 5 to 3" is not a range
    return ScriptureRef(book, ch, v1, v2 or v1, spoken.strip())


def _num(s: str | None) -> int | None:
    return word_number(s) if s else None


def _find(text: str) -> list[tuple[int, int, ScriptureRef]]:
    lookup, a, b_, c, d = _patterns()
    found: list[tuple[int, int, ScriptureRef]] = []
    cased = any(ch.isupper() for ch in text)  # text without any capitals (e.g. lower-cased ASR) can't use the rule

    def overlaps(s: int, e: int) -> bool:
        return any(s < fe and e > fs for fs, fe, _ in found)

    for pat in (b_, a, c):
        for m in pat.finditer(text):
            if overlaps(m.start(), m.end()):
                continue
            gd = m.groupdict()
            ch = _num(gd.get("ch")) if gd.get("ch") else _num(gd.get("ord"))
            if cased and not re.match(r"[A-Z0-9]", m["book"]) and not m["book"].lower().startswith(_ORDINAL_WORDS):
                continue  # "job 14 of the year": speech recognition capitalizes book names
            ref = _make(_book_code(m["book"], lookup), ch, _num(gd.get("v1")), _num(gd.get("v2")), m.group())
            if ref is None:
                continue
            if pat is a and ref.verse_start is None and not re.search(r"\d|chapter", m.group(), re.I):
                continue  # "Mark two" without digits or "chapter" is too likely ordinary speech
            found.append((m.start(), m.end(), ref))
    for m in d.finditer(text):
        if not overlaps(m.start(), m.end()) and (ref := _make("PSA", _num(m["ord"]), None, None, m.group())):
            found.append((m.start(), m.end(), ref))
    return sorted(found, key=lambda f: f[0])


def find_references(text: str) -> list[ScriptureRef]:
    """Explicit references (with a book name), in order of appearance."""
    return [r for _, _, r in _find(text)]


SERMON_CHAPTER_NAMED = 3
_REL_VERSE = re.compile(rf"\b(?:and\s+)?verses?\s+(?P<v1>{NUM})\b(?:\s*{_RANGE}\s*(?P<v2>{NUM})\b)?", re.I)
_REL_NEXT = re.compile(r"\b(?:the\s+)?(?:next\s+verse|verse\s+after\s+that|following\s+verse)\b", re.I)
_REL_CHAPTER = re.compile(rf"\bchapter\s+(?P<ch>{NUM})\b(?!\s+of\b)", re.I)


class ReferenceTracker:
    """Per-session reference state: resolves "verse 17" / "the next verse" / "chapter 4"."""

    def __init__(self) -> None:
        self.last: ScriptureRef | None = None
        # Passages announced with a range ("Hebrews 12 verses 18 through 29"): the sermon's text. Live 2026-12-06,
        # 40 minutes on, "verse 25" came after "Galatians 6" (18 verses) and was lost; it meant Hebrews 12:25.
        self.passages: list[ScriptureRef] = []
        self.named: dict[tuple[str, int], int] = {}  # chapter -> times named (the sermon's chapter is named most)

    def scan(self, text: str) -> list[ScriptureRef]:
        explicit = _find(text)

        def free(m: re.Match[str]) -> bool:
            return not any(m.start() < e and m.end() > s for s, e, _ in explicit)

        events: list[tuple[int, ScriptureRef | re.Match[str]]] = [(s, r) for s, _e, r in explicit]
        for pat in (_REL_VERSE, _REL_NEXT, _REL_CHAPTER):
            events.extend((m.start(), m) for m in pat.finditer(text) if free(m))
        out: list[ScriptureRef] = []
        for _pos, ev in sorted(events, key=lambda e: e[0]):
            new = ev if isinstance(ev, ScriptureRef) else self._resolve(ev)
            if new is not None:
                self.last = new
                out.append(new)
                if not new.relative:
                    self.named[(new.book, new.chapter)] = self.named.get((new.book, new.chapter), 0) + 1
                if not new.relative and new.verse_start is not None and (new.verse_end or 0) > new.verse_start:
                    self.passages = [p for p in self.passages if (p.book, p.chapter) != (new.book, new.chapter)]
                    self.passages.insert(0, new)
        return out

    def _resolve(self, m: re.Match[str]) -> ScriptureRef | None:
        last = self.last
        if last is None:
            return None
        if m.re is _REL_NEXT:
            v = (last.verse_end or last.verse_start or 0) + 1
            ok = exists(last.book, last.chapter, v)
            return replace(last, verse_start=v, verse_end=v, spoken=m.group(), relative=True) if ok else None
        if m.re is _REL_VERSE:
            made = _make(last.book, last.chapter, _num(m["v1"]), _num(m["v2"]), m.group())
            if made is None:  # no such verse there: the announced passage, only if the number is inside its range
                v1 = _num(m["v1"])
                home = next((p for p in self.passages if p.verse_start is not None and v1 is not None
                             and p.verse_start <= v1 <= (p.verse_end or p.verse_start)), None)  # fmt: skip
                if home is not None:
                    made = _make(home.book, home.chapter, v1, _num(m["v2"]), m.group())
                elif self.named:  # the chapter named most often (3+ times): the sermon's chapter
                    (book, ch), n = max(self.named.items(), key=lambda kv: kv[1])
                    if n >= SERMON_CHAPTER_NAMED:
                        made = _make(book, ch, v1, _num(m["v2"]), m.group())
        else:
            made = _make(last.book, _num(m["ch"]), None, None, m.group())
        return replace(made, relative=True) if made else None
