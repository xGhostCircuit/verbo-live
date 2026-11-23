"""Scripture context for one Russian → English translation (P12, step RE4).

For each reference the Russian pastor makes (Synodal numbers): the English reference (English numbers, e.g. Synodal
«Псалом 22» = Psalm 23), the English verse text from the chosen edition (ESV by default, KJV if ESV is not imported
here), and the numbers the checks must accept (a Russian "22" correctly becomes an English "23").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby

from churchtranslate.bible.books import BY_CODE
from churchtranslate.bible.english import EDITIONS, EnglishBible, EnglishVerse, chapter_to_english, to_english
from churchtranslate.bible.references_ru import RuRef

Verse = tuple[str, int, int]
MAX_VERSES_IN_PROMPT = 4  # as English → Russian (bible/context.py)
READ_AHEAD_VERSES = 3  # after «Римлянам 5:14» the pastor usually reads on


def _en_name(book: str) -> str:
    return "Psalm" if book == "PSA" else BY_CODE[book].en


@dataclass
class EnglishContext:
    ref: RuRef
    english: list[Verse]  # [] for a chapter reference or a verse with no English equivalent (a psalm title)
    en_chapter: int
    verses: list[EnglishVerse] = field(default_factory=list)

    @property
    def en_label(self) -> str:
        """ "Psalm 23:1", "Romans 5:14", "Hebrews 5:8-9", "Psalm 23"."""
        name = _en_name(self.ref.book)
        if self.ref.verse_start is None:
            return f"{name} {self.en_chapter}"
        if not self.english:
            return f"{name} — title verse, not numbered in English"
        parts = []
        for ch, vs in groupby(self.english, key=lambda v: v[1]):
            nums = [v[2] for v in vs]
            parts.append(f"{ch}:{nums[0]}" + (f"-{nums[-1]}" if nums[-1] != nums[0] else ""))
        return f"{name} {'; '.join(parts)}"

    @property
    def renumbered(self) -> bool:
        if self.ref.verse_start is None:
            return self.en_chapter != self.ref.chapter
        return self.english != [(self.ref.book, self.ref.chapter, v) for v in self._synodal_verses()]

    def _synodal_verses(self) -> list[int]:
        if self.ref.verse_start is None:
            return []
        return list(range(self.ref.verse_start, (self.ref.verse_end or self.ref.verse_start) + 1))

    def number_equivalents(self) -> dict[str, set[str]]:
        """Russian (Synodal) number -> English numbers that correctly render it."""
        eq: dict[str, set[str]] = {str(self.ref.chapter): {str(self.en_chapter)} | {str(v[1]) for v in self.english}}
        if self.english:
            all_en = {str(e[2]) for e in self.english}
            for v in self._synodal_verses():
                eq.setdefault(str(v), set()).update(all_en)
        return eq


def _mapped(book: str, chapter: int, synodal_verses: range) -> list[Verse]:
    out: list[Verse] = []
    for v in synodal_verses:
        out += [e for e in to_english(book, chapter, v) if e not in out]
    return out


def build_context_ru_en(refs: list[RuRef], bible: EnglishBible | None, ahead: int = 0) -> list[EnglishContext]:
    out: list[EnglishContext] = []
    for r in refs:
        english: list[Verse] = []
        if r.verse_start is not None:
            english = _mapped(r.book, r.chapter, range(r.verse_start, (r.verse_end or r.verse_start) + 1))
        en_ch = english[0][1] if english else chapter_to_english(r.book, r.chapter)
        fetch = list(english)
        if ahead:
            first = (r.verse_end or r.verse_start or 0) + 1
            fetch += [e for e in _mapped(r.book, r.chapter, range(first, first + ahead)) if e not in fetch]
        texts: list[EnglishVerse] = []
        if bible is not None:
            for b, ch, v in fetch[:MAX_VERSES_IN_PROMPT]:
                texts += bible.verses(b, ch, v, v)
        out.append(EnglishContext(r, english, en_ch, texts))
    return out


def _rules(edition: str) -> list[str]:
    short = EDITIONS[edition]["short"]
    return [
        "Scripture rules:",
        "- Say each reference with the English book name and the English numbers shown above, written as digits "
        '("Psalm 23", "John 3:16").',
        f"- If the pastor reads a verse word for word, use the {short} wording above for exactly the words he reads.",
        "- If he paraphrases, retells or reads only part, translate his own words. "
        "Never add verse text he did not say.",
    ]


def _verse_lines(c: EnglishContext) -> list[str]:
    return [f'  {v.chapter}:{v.verse} "{v.text}"' for v in c.verses]


def scripture_block_ru_en(
    contexts: list[EnglishContext], edition: str, recent: list[EnglishContext] | None = None
) -> str:
    """Prompt section for the translator. Empty when no reference is current or recent."""
    name = EDITIONS[edition]["name"]
    if not contexts and recent:
        lines = [f"The pastor recently announced this passage and may be reading it now ({name}):"]
        for c in recent:
            lines.append(f'- Russian «{c.ref.label_ru}» = English "{c.en_label}"')
            lines += _verse_lines(c)
        return "\n".join([*lines, *_rules(edition)[2:]])
    if not contexts:
        return ""
    lines = [f"Bible references in this segment, in the English Bible English listeners use ({name}):"]
    for c in contexts:
        line = f'- Russian «{c.ref.label_ru}» = English "{c.en_label}"'
        if c.ref.verse_start is not None and not c.english:
            line = (
                f"- Russian «{c.ref.label_ru}»: a psalm title, which English Bibles do not number as a verse; "
                "keep the reference as spoken"
            )
        elif c.renumbered:
            line += " (English numbering differs from the Russian: say the English numbers)"
        if c.ref.relative:
            line += " (the pastor did not repeat the book name; it is assumed from his last reference)"
        lines.append(line)
        lines += _verse_lines(c)
    return "\n".join([*lines, *_rules(edition)])


def number_equivalents_ru_en(contexts: list[EnglishContext]) -> dict[str, set[str]]:
    eq: dict[str, set[str]] = {}
    for c in contexts:
        for k, v in c.number_equivalents().items():
            eq.setdefault(k, set()).update(v)
    return eq
