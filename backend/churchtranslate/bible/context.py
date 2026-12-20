"""Scripture context for one translation (B3, B4).

For each detected reference: the Russian Synodal reference (owner decision 2026-11-11:
Russian says the Synodal number, e.g. Psalm 68 -> «Псалом 67»; the operator sees both),
the verified Synodal text for quoted verses, and the numbers the checks must accept
(an English "68" correctly becomes a Russian "67").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby

from churchtranslate.bible.books import BY_CODE
from churchtranslate.bible.references import ScriptureRef
from churchtranslate.bible.store import SynodalBible, VerseText
from churchtranslate.bible.versification import Verse, chapter_to_synodal, to_synodal

MAX_VERSES_IN_PROMPT = 4  # enough for a read passage; keeps the prompt short on a shared GPU
READ_AHEAD_VERSES = 3  # B5: after "Psalm 68, verse 1" the pastor usually reads on


@dataclass
class ScriptureContext:
    ref: ScriptureRef
    synodal: list[Verse]  # [] for a chapter reference (no verse) or a verse with no Synodal equivalent
    syn_chapter: int
    verses: list[VerseText] = field(default_factory=list)  # verified Synodal text (at most MAX_VERSES_IN_PROMPT)

    @property
    def book_ru(self) -> str:
        return "Псалом" if self.ref.book == "PSA" else BY_CODE[self.ref.book].ru

    @property
    def syn_label(self) -> str:
        """«Псалом 67:2», «От Иоанна 3:16-18», «Псалом 9:22-24», «Псалом 67»."""
        if self.ref.verse_start is None:
            return f"{self.book_ru} {self.syn_chapter}"
        if not self.synodal:
            return f"{self.book_ru} — нет в Синодальном переводе"
        parts = []
        for ch, vs in groupby(self.synodal, key=lambda v: v[1]):
            nums = [v[2] for v in vs]
            parts.append(f"{ch}:{nums[0]}" + (f"-{nums[-1]}" if nums[-1] != nums[0] else ""))
        return f"{self.book_ru} {'; '.join(parts)}"

    @property
    def renumbered(self) -> bool:
        if self.ref.verse_start is None:
            return self.syn_chapter != self.ref.chapter
        spoken = [(self.ref.book, self.ref.chapter, v) for v in self._english_verses()]
        return self.synodal != spoken

    def _english_verses(self) -> list[int]:
        if self.ref.verse_start is None:
            return []
        return list(range(self.ref.verse_start, (self.ref.verse_end or self.ref.verse_start) + 1))

    def number_equivalents(self) -> dict[str, set[str]]:
        """English number -> Russian numbers that correctly render it."""
        eq: dict[str, set[str]] = {str(self.ref.chapter): {str(self.syn_chapter)} | {str(v[1]) for v in self.synodal}}
        if self.synodal:
            for v in self._english_verses():
                eq.setdefault(str(v), set()).update(str(s[2]) for s in to_synodal(self.ref.book, self.ref.chapter, v))
            # a range "4-7" may become "3-6": accept any Synodal verse number of the passage for the end points
            all_syn = {str(s[2]) for s in self.synodal}
            for v in self._english_verses()[:1] + self._english_verses()[-1:]:
                eq[str(v)] |= all_syn
        return eq


def _mapped(book: str, chapter: int, english_verses: range) -> list[Verse]:
    out: list[Verse] = []
    for v in english_verses:
        out += [s for s in to_synodal(book, chapter, v) if s not in out]
    return out


def build_context(refs: list[ScriptureRef], bible: SynodalBible | None, ahead: int = 0) -> list[ScriptureContext]:
    """ahead: also fetch the next English verses (or a chapter's first verses), in case the pastor reads on."""
    out: list[ScriptureContext] = []
    for r in refs:
        verses: list[Verse] = []
        if r.verse_start is not None:
            verses = _mapped(r.book, r.chapter, range(r.verse_start, (r.verse_end or r.verse_start) + 1))
        syn_ch = verses[0][1] if verses else chapter_to_synodal(r.book, r.chapter)
        fetch = list(verses)
        if ahead:
            first = (r.verse_end or r.verse_start or 0) + 1
            fetch += [s for s in _mapped(r.book, r.chapter, range(first, first + ahead)) if s not in fetch]
        texts: list[VerseText] = []
        if bible is not None and r.sure:  # not sure which chapter "verse 6" is in: the number only, never its text
            for b, ch, v in fetch[:MAX_VERSES_IN_PROMPT]:
                if (t := bible.verse(b, ch, v)) is not None:
                    texts.append(t)
        out.append(ScriptureContext(r, verses, syn_ch, texts))
    return out


RULES = [
    "Scripture rules:",
    "- Say each reference with the Synodal book name and Synodal numbers shown above, written as digits "
    "(«Псалом 22», «От Иоанна 3:16»).",
    "- If the pastor reads a verse word for word, use the Synodal wording above for exactly the words he reads.",
    "- If he paraphrases, retells or reads only part, translate his own words. Never add verse text he did not say, "
    "nor who is speaking in the verse.",
]


def scripture_block(contexts: list[ScriptureContext], recent: list[ScriptureContext] | None = None) -> str:
    """Prompt section for the translator (and reviewer). Empty when no reference is current or recent.

    recent: a passage announced in an earlier segment that the pastor may be reading now (B5).
    """
    if not contexts and recent:
        lines = ["The pastor recently announced this passage and may be reading it now (Russian Synodal Bible):"]
        for c in recent:
            lines.append(f'- English "{c.ref.label}" = Synodal «{c.syn_label}»')
            lines += [f"  {v.chapter}:{v.verse} «{v.text}»" for v in c.verses]
        return "\n".join([*lines, *RULES[2:]])
    if not contexts:
        return ""
    lines = ["Bible references in this segment, in the Russian Synodal Bible that Russian listeners use:"]
    for c in contexts:
        line = f'- English "{c.ref.label}" = Synodal «{c.syn_label}»'
        if c.ref.verse_start is not None and not c.synodal:
            line = (
                f'- English "{c.ref.label}": this verse has no separate verse in the Synodal Bible; '
                "keep the reference as spoken"
            )
        elif c.renumbered:
            line += " (the Synodal numbering differs from the English: say the Synodal numbers)"
        lines.append(line)
        for v in c.verses:
            lines.append(f"  {v.chapter}:{v.verse} «{v.text}»")
    return "\n".join([*lines, *RULES])


def number_equivalents(contexts: list[ScriptureContext]) -> dict[str, set[str]]:
    eq: dict[str, set[str]] = {}
    for c in contexts:
        for k, v in c.number_equivalents().items():
            eq.setdefault(k, set()).update(v)
    return eq
