"""Which Bible verse is the pastor reading, when he did not say the reference? (owner 2026-11-18/19: "when the Bible
is read, speak the EXACT verse", exact Bible text, review item C).

Live 2026-11-18 the ESV came out word-perfect whenever the reference was detected first (Ephesians 2:1-6,
2 Thessalonians 1:9), but a verse quoted without a usable reference was paraphrased: Romans 8:7 three different ways,
2 Corinthians 5:21 twice. This finds such a verse from the pastor's own words in the Russian Synodal Bible.

Only words already spoken are compared (nothing predicted). A verse is reported only when most of its words were
said AND enough distinctive words match; ordinary sermon speech that shares a few words with some verse is not a
reading. Words are compared by their first letters (read_aloud.stems), so Russian endings still match.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict

from churchtranslate.bible.read_aloud import UNREAD_EDGE_WORDS, read_share, stems
from churchtranslate.bible.store import SynodalBible, VerseText

FIND_SHARE = 0.6  # stricter than READ_SHARE (0.5): the whole Bible is searched, not only the announced passage
MIN_MATCHED = 6  # distinctive words that must match: a short phrase like «Бог есть любовь» is not enough
MIN_SPOKEN_STEMS = 6
COMMON_LIMIT = 1500  # a stem in more verses than this («который», «Господь») does not pick candidates
CANDIDATES = 25
READING_RUN = 4  # words of a verse said in a row, right before its unread end: he is reading it


class VerseFinder:
    """In-memory index of the Synodal Bible (built once, ~31,000 verses)."""

    def __init__(self, bible: SynodalBible) -> None:
        self.bible = bible
        self._lock = threading.Lock()
        self._verses: list[VerseText] | None = None
        self._stems: list[frozenset[str]] = []
        self._index: dict[str, list[int]] = {}

    def _build(self) -> None:
        with self._lock:
            if self._verses is not None:
                return
            verses = self.bible.all_verses()
            index: dict[str, list[int]] = defaultdict(list)
            vstems: list[frozenset[str]] = []
            for i, v in enumerate(verses):
                s = frozenset(stems(v.text))
                vstems.append(s)
                for w in s:
                    index[w].append(i)
            self._stems, self._index = vstems, {k: ids for k, ids in index.items() if len(ids) <= COMMON_LIMIT}
            self._verses = verses

    def find(self, spoken: str) -> list[tuple[VerseText, float]]:
        """Verses the pastor read in `spoken` (best first, consecutive verses of one passage), with their share."""
        said = stems(spoken)
        if len(said) < MIN_SPOKEN_STEMS:
            return []
        self._build()
        verses = self._verses
        assert verses is not None
        hits: Counter[int] = Counter()
        for w in said:
            for i in self._index.get(w, ()):
                hits[i] += 1
        found: list[tuple[int, float]] = []
        for i, n in hits.most_common(CANDIDATES):
            if n < MIN_MATCHED // 2:
                break
            matched = len(self._stems[i] & said)
            share = read_share(verses[i].text, spoken)
            if matched >= MIN_MATCHED and share >= FIND_SHARE:
                found.append((i, share))
        if not found:
            return []
        best = max(found, key=lambda x: (x[1], len(self._stems[x[0]])))
        b = verses[best[0]]
        # keep the best verse and others of the same chapter (he read two or three verses in a row)
        same = [(i, s) for i, s in found if (verses[i].book, verses[i].chapter) == (b.book, b.chapter)]
        same.sort(key=lambda x: verses[x[0]].verse)
        return [(verses[i], s) for i, s in same]

    def reading(self, spoken: str, min_run: int = READING_RUN) -> VerseText | None:
        """A verse he is reading but has not finished: `min_run` of its words (3+ letters) said in a row, and none of
        the words after them (at least two) yet. Precision waits for those before translating (live 2026-11-22: Acts
        20:20 cut at «…ничего полезного, | о чём вам…» gave "anything useful" twice and then the whole ESV verse)."""
        said = stems(spoken)
        if len(said) < min_run:
            return None
        self._build()
        verses = self._verses
        assert verses is not None
        hits: Counter[int] = Counter()
        for w in said:
            for i in self._index.get(w, ()):
                hits[i] += 1
        best: tuple[int, VerseText] | None = None
        for i, n in hits.most_common(CANDIDATES):
            if n < min_run:
                break
            v = verses[i]
            flags = [bool(s & said) for w in v.text.split() if (s := stems(w))]
            tail = len(flags) - (max((k for k, f in enumerate(flags) if f), default=-1) + 1)
            run = 0
            for f in reversed(flags[: len(flags) - tail]):
                if not f:
                    break
                run += 1
            if run >= min_run and tail >= UNREAD_EDGE_WORDS and (best is None or run > best[0]):
                best = (run, v)
        return best[1] if best else None
