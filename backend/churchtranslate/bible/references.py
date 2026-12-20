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
from collections.abc import Callable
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
    sure: bool = True  # False: "verse 6" could belong to another open chapter too, and his words do not tell which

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
def _patterns() -> tuple[dict[str, str], re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str],
                         re.Pattern[str]]:  # fmt: skip
    lookup: dict[str, str] = {}
    full: list[str] = []
    abbr: list[str] = []
    for b in BOOKS:
        for name, is_abbr in english_names(b):
            lookup[name] = b.code
            (abbr if is_abbr else full).append(name)
    book = _alt(full)
    verse_part = (
        rf"(?:\s*:\s*|\s*,?\s+(?:(?:and|in)\s+)?(?:verses?|vv?\.)\s+|\s+(?=(?:{NUM_WORDS})\b)|"
        r"\s*,?\s+(?=\d)|\s*,\s*(?=\d))"
    )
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
    e = re.compile(  # "in verse 17 of Hebrews 11"
        rf"\bverses?\s+(?P<v1>{NUM})(?:\s*{_RANGE}\s*(?P<v2>{NUM}))?\s+(?:of|in)\s+(?:the\s+book\s+of\s+)?"
        rf"(?P<book>{book})\s*,?\s+(?:chapter\s+)?(?P<ch>{NUM})\b",
        re.I,
    )
    return lookup, a, b_, c, d, e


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
    lookup, a, b_, c, d, e_ = _patterns()
    found: list[tuple[int, int, ScriptureRef]] = []
    cased = any(ch.isupper() for ch in text)  # text without any capitals (e.g. lower-cased ASR) can't use the rule

    def overlaps(s: int, e: int) -> bool:
        return any(s < fe and e > fs for fs, fe, _ in found)

    for pat in (e_, b_, a, c):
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
            if (pat is a and ref.verse_start is None and not re.search(r"\d|chapter", m.group(), re.I)
                    and not m["book"].lower().startswith(_ORDINAL_WORDS)):  # fmt: skip
                continue  # "Mark two" without digits or "chapter" is too likely ordinary speech; "First John four" not
            found.append((m.start(), m.end(), ref))
    for m in d.finditer(text):
        if not overlaps(m.start(), m.end()) and (ref := _make("PSA", _num(m["ord"]), None, None, m.group())):
            found.append((m.start(), m.end(), ref))
    return sorted(found, key=lambda f: f[0])


def find_references(text: str) -> list[ScriptureRef]:
    """Explicit references (with a book name), in order of appearance."""
    return [r for _, _, r in _find(text)]


SERMON_CHAPTER_NAMED = 3
OPEN_CHAPTER_S = 900.0  # a chapter stays open this long (audio seconds) after it was last named or read
SERMON_BACK_S = 180.0  # another passage named longer ago than this: "verse 6" is the sermon's chapter again
SURE_S = 45.0  # "Matthew chapter 1 … in verse 16": the chapter he turned to or read this short ago
_REL_VERSE = re.compile(rf"\b(?:and\s+)?verses?\s+(?P<v1>{NUM})\b(?:\s*{_RANGE}\s*(?P<v2>{NUM})\b)?", re.I)
_REL_NEXT = re.compile(r"\b(?:the\s+)?(?:next\s+verse|verse\s+after\s+that|following\s+verse)\b", re.I)
_REL_CHAPTER = re.compile(rf"\bchapter\s+(?P<ch>{NUM})\b(?!\s+of\b)", re.I)
# "…joint heirs, as Ephesians 1 talks about": cited in passing, he does not leave his passage for it
_IN_PASSING = re.compile(r"\bas\s+(?:(?!look|turn|go|read)[\w']+\s+){0,4}$", re.I)


@dataclass
class OpenChapter:
    """A chapter named or read lately. `order` breaks ties between things said in the same piece."""

    book: str
    chapter: int
    at_s: float = 0.0  # audio time it was last named or read
    order: int = 0
    named: int = 0  # the sermon's chapter is named most
    current: bool = True  # False: only cited in passing so far


class ReferenceTracker:
    """Per-session reference state: resolves "verse 17" / "the next verse" / "chapter 4".

    Live 2026-12-20: "verse two" (Galatians 4:2) became Genesis 3:2 and "verse six" (Galatians 4:6) Ephesians 1:6,
    because only the last chapter named counted. Now the chapters of the last 15 minutes stay open side by side, and a
    verse number alone is the one whose text he is saying (`fits`); otherwise the chapter he last turned to or read."""

    def __init__(self) -> None:
        self.last: ScriptureRef | None = None
        # Passages announced with a range ("Hebrews 12 verses 18 through 29"): the sermon's text. Live 2026-12-06,
        # 40 minutes on, "verse 25" came after "Galatians 6" (18 verses) and was lost; it meant Hebrews 12:25.
        self.passages: list[ScriptureRef] = []
        self.chapters: dict[tuple[str, int], OpenChapter] = {}
        self._order = 0

    def _touch(self, book: str, chapter: int, now_s: float, named: bool, current: bool = True) -> None:
        self._order += 1
        c = self.chapters.setdefault((book, chapter), OpenChapter(book, chapter, current=current))
        c.named += named
        c.at_s = now_s
        if current:
            c.order, c.current = self._order, True

    def was_read(self, book: str, chapter: int, verse: int, now_s: float, quoted_only: bool = False) -> None:
        """He just read this verse aloud: its chapter is where he is (and "the next verse" follows it).
        quoted_only: from a chapter nobody named; it opens, but "verse 6" still means the passage he is in."""
        self._touch(book, chapter, now_s, named=False, current=not quoted_only)
        if not quoted_only:
            self.last = ScriptureRef(book, chapter, verse, verse)

    def _sermon(self) -> OpenChapter | None:
        """The chapter named most often (3+ times)."""
        c = max(self.chapters.values(), key=lambda c: c.named, default=None)
        return c if c is not None and c.named >= SERMON_CHAPTER_NAMED else None

    def open_chapters(self, now_s: float) -> list[tuple[str, int]]:
        """Chapters he may be reading from, the most likely first. The sermon's chapter never closes."""
        live = [c for c in self.chapters.values() if now_s - c.at_s <= OPEN_CHAPTER_S or c is self._sermon()]
        live.sort(key=lambda c: (c.current, c.order), reverse=True)
        out = [(c.book, c.chapter) for c in live]
        return list(dict.fromkeys(out + [(p.book, p.chapter) for p in self.passages]))

    def scan(self, text: str, now_s: float = 0.0,
             fits: Callable[[list[ScriptureRef]], ScriptureRef | None] | None = None,
             ) -> list[ScriptureRef]:  # fmt: skip
        """References in `text`. now_s: audio time. fits: which of these verses he is saying in this piece, if any."""
        explicit = _find(text)

        def free(m: re.Match[str]) -> bool:
            return not any(m.start() < e and m.end() > s for s, e, _ in explicit)

        events: list[tuple[int, ScriptureRef | re.Match[str]]] = [(s, r) for s, _e, r in explicit]
        for pat in (_REL_VERSE, _REL_NEXT, _REL_CHAPTER):
            events.extend((m.start(), m) for m in pat.finditer(text) if free(m))
        out: list[ScriptureRef] = []
        for pos, ev in sorted(events, key=lambda e: e[0]):
            new = ev if isinstance(ev, ScriptureRef) else self._resolve(ev, now_s, fits, bool(out))
            later = next((r for s, _e, r in explicit if s > pos), None)
            here = (new.book, new.chapter) if new is not None else ("", 0)
            if (new is not None and new.relative and later is not None and new.verse_start is not None
                    and later.verse_start is None and (later.book, later.chapter) != here):  # fmt: skip
                new = replace(new, sure=False)  # "I'll read verses 4 and 5 … in Galatians chapter 4"
            if new is None:
                continue
            out.append(new)
            if new.relative:
                if new.sure or (self.last is not None and here == (self.last.book, self.last.chapter)):
                    self.last = new
                if new.sure:
                    self._touch(*here, now_s, named=False)
                continue
            passing = bool(_IN_PASSING.search(text[:pos])) and new.verse_start is None and bool(self.chapters)
            self._touch(*here, now_s, named=True, current=not passing)
            if not passing:
                self.last = new
            if new.verse_start is not None and (new.verse_end or 0) > new.verse_start:
                self.passages = [p for p in self.passages if (p.book, p.chapter) != here]
                self.passages.insert(0, new)
        return out

    def _resolve(self, m: re.Match[str], now_s: float, fits: Callable[[list[ScriptureRef]], ScriptureRef | None] | None,
                 same_piece: bool) -> ScriptureRef | None:  # fmt: skip
        last = self.last
        if last is None:
            return None
        if m.re is _REL_NEXT:
            v = (last.verse_end or last.verse_start or 0) + 1
            ok = exists(last.book, last.chapter, v)
            return replace(last, verse_start=v, verse_end=v, spoken=m.group(), relative=True) if ok else None
        if m.re is _REL_CHAPTER:
            made = _make(last.book, _num(m["ch"]), None, None, m.group())
            return replace(made, relative=True) if made else None
        v1, v2 = _num(m["v1"]), _num(m["v2"])
        made = _make(last.book, last.chapter, v1, v2, m.group())
        if made is not None and same_piece:  # "in Luke chapter 1, it says in verse 34"
            return replace(made, relative=True)
        # every open chapter with this verse; a passage announced with a range only for a verse inside it
        chapters = [(last.book, last.chapter), *self.open_chapters(now_s)]
        inside = [
            (p.book, p.chapter)
            for p in self.passages
            if p.verse_start is not None and v1 is not None and p.verse_start <= v1 <= (p.verse_end or 0)
        ]
        sermon = self._sermon()
        options: dict[tuple[str, int], ScriptureRef] = {}
        for book, ch in dict.fromkeys(chapters):
            if (ref := _make(book, ch, v1, v2, m.group())) is not None:
                options[(book, ch)] = replace(ref, relative=True)
        if fits is not None and options and (best := fits(list(options.values()))) is not None:
            return best
        here = self.chapters.get((last.book, last.chapter))
        stale = here is None or now_s - here.at_s > SERMON_BACK_S or not here.current
        home = inside[:1] + ([(sermon.book, sermon.chapter)] if sermon else [])
        pick = next((k for k in home if k in options), None)
        if made is not None and not (stale and pick):
            pick = (last.book, last.chapter)
        if pick is None:
            return None  # no such verse where he is: nothing invented
        there = self.chapters.get(pick)
        just_named = there is not None and there.current and now_s - there.at_s <= SURE_S
        announced = any((p.book, p.chapter, p.verse_start, p.verse_end) == (*pick, v1, v2 or v1) for p in self.passages)
        return replace(options[pick], sure=len(options) == 1 or announced or just_named)
