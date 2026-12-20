"""Is the pastor reading a verse aloud right now? (owner 2026-11-18: "when the speaker reads a Bible text, it will
automatically read that Bible text in English ESV, and if we translate to Russian then RST").

A verse counts as read aloud when most of its words are in what the pastor just said. Words are compared by their
first letters, so Russian endings («стоящим» / «стоявшим», «живого» / «живаго») and Whisper's spellings («не
обрезанный» / «необрезанный») still match. Nothing is predicted: only words already spoken are compared.
Measured on YouTube ru-sermon-A (1 Samuel 17:26, 29, 33, 37 read aloud): see tests/unit/test_read_aloud.py.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from itertools import pairwise

STEM = 5  # letters compared per word
MIN_WORDS = 4  # a verse shorter than this cannot be told from ordinary speech
# This share of the verse's words spoken: he is reading it (or a part of it). Measured: verses read aloud 0.52-0.89
# (26 was split over two pieces: 0.52 + 0.65); the nearest other verses scored at most 0.43; commentary 0.09.
READ_SHARE = 0.5
READ_WHOLE = 0.8  # read (almost) completely: the translation must contain the Bible text
QUOTED_ENOUGH = 0.7  # this share of the Bible text's words in the translation: it was quoted

_WORD = re.compile(r"[a-zа-яё]+", re.I)


def stems(text: str) -> set[str]:
    """Word stems of 3+ letters, lowercase, ё = е; «не обрезанный» also gives «необре»."""
    t = text.lower().replace("ё", "е")
    words = _WORD.findall(t)
    out = {w[:STEM] for w in words if len(w) >= 3}
    out |= {(a + b)[:STEM] for a, b in pairwise(words) if a in ("не", "ни")}
    return out


def read_share(verse_text: str, spoken: str) -> float:
    """Share of the verse's words that are in `spoken` (0 for a verse too short to judge)."""
    v = stems(verse_text)
    if len(v) < MIN_WORDS:
        return 0.0
    return len(v & stems(spoken)) / len(v)


def is_read_aloud(verse_text: str, spoken: str) -> bool:
    return read_share(verse_text, spoken) >= READ_SHARE


def quoted(bible_text: str, translation: str) -> bool:
    """The translation contains (most of) the Bible text's words."""
    v = stems(bible_text)
    return not v or len(v & stems(translation)) / len(v) >= QUOTED_ENOUGH


def said_twice(bible_text: str, translation: str, spoken: str) -> bool:
    """The translation has the verse AND the same words again in the translator's own version (replay of live
    2026-12-20: "that we might receive the adoption as sons" -> «дабы нам получить усыновление.» Чтобы мы получили
    усыновление как сыновья). Not when he said those words twice himself."""

    def words(text: str) -> list[str]:
        return [w[:STEM] for w in _WORD.findall(text.lower().replace("ё", "е")) if len(w) >= 3]

    verse, ru = words(bible_text), words(translation)
    for b in SequenceMatcher(None, ru, verse, autojunk=False).get_matching_blocks():  # the verse itself, once
        ru[b.a : b.a + b.size] = [""] * b.size
    again = (set(ru) & set(verse)) - {""}
    en = [w for w in words(spoken) if w[:4] not in ("that", "this", "they", "were", "with", "then", "what")]
    his = {w for w in en if en.count(w) > 1}
    return (len(again) >= 3 or sum(len(w) >= 4 for w in again) >= 2) and len(his) < 2


UNREAD_EDGE_WORDS = 2  # words of 3+ letters: an unread start or end of a verse shorter than this is not reported


def unread_edges(verse_text: str, spoken: str) -> tuple[str, str]:
    """The start and the end of a verse that were NOT spoken (empty when read). Live 2026-11-22 (Acts 20:20): he read
    «…и чему не учил бы вас.» and only in the next piece «всенародно и по домам»; the clause «и чему не учил вас
    всенародно и по домам» counted as read (its first words were spoken), so the ESV's "in public and from house to
    house" was given — and said again with the next piece."""
    said = stems(spoken)
    words = verse_text.split()

    def run(seq: list[str]) -> list[str]:
        out: list[str] = []
        for w in seq:
            s = stems(w)
            if s and s & said:
                break
            out.append(w)
        while out and not stems(out[-1]):  # never end the run on a short word («и», «по»)
            out.pop()
        return out

    def phrase(ws: list[str]) -> str:
        return " ".join(ws).strip(" ,;:.") if sum(bool(stems(w)) for w in ws) >= UNREAD_EDGE_WORDS else ""

    head = run(words)
    tail = run(words[::-1])[::-1]
    if len(head) >= len(words):  # nothing of it was said
        return "", ""
    return phrase(head), phrase(tail)
