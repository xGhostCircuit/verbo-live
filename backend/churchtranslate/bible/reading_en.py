"""Which Bible words is the pastor reading right now, and which Synodal words are they? (English → Russian)

Owner: when he reads the Bible, the Russian voice speaks the exact Synodal text of WHAT HE READ: no paraphrase, no
verse and no part of a verse he did not read. Live 2026-12-20, 11 of 24 readings were paraphrased, because a verse was
judged by how much of the VERSE was said, and a piece of 1-4 s is often only a third of it (Luke 2:7: each third scored
0.24-0.38). Here it is judged by how much of HIS WORDS is in the verse: the best unbroken run of his words that follows
the verse in the verse's own order (ESV and KJV words together, because he reads the NKJV).

- A verse just announced or the next one after a verse he read needs few words, an open chapter more, the rest of the
  Bible the most (RULES). Two verses that fit equally well: none is reported.
- The words right before this piece count as evidence, but this piece must go on with the verse.
- synodal_part() gives only the clauses of the Synodal verse that he read. The two languages are matched by how often
  a Russian and an English word stand in the same verse of the whole Bible (31,000 verse pairs on this computer).

Everything is local: no model, no internet. The index is built once per app start, in the background.
"""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from churchtranslate.bible.english import EnglishBible
from churchtranslate.bible.read_aloud import STEM, UNREAD_EDGE_WORDS
from churchtranslate.bible.store import SynodalBible
from churchtranslate.bible.versification import to_synodal

Key = tuple[str, int, int]  # book, English chapter, English verse
_WORD = re.compile(r"[a-zа-я]+")
_NEW_SENTENCE = re.compile(r"(?<=[.?!])\s|(?<=[a-z,])\s(?=[A-Z](?!['\s]))")  # recognizers often leave out the full stop
# Words that do not tell WHICH verse it is (everything else is a "telling" word).
_COMMON_WORDS = (
    "the and for that with you your his him her she they them their not but are was were who whom have has had "
    "this these those all from shall will unto upon into out our ours one man men god lord jesus christ said say "
    "says saying then there when what which also even because let may might must would could should how why can "
    "did does been being about after before again any came come comes coming going goes went get got here its "
    "just like know more now off only other over see some than thee thou thy thine too very way well where while "
    "yet don isn himself themselves every through make made many much thing things gonna didn doesn"
)
COMMON = {w[:STEM] for w in _COMMON_WORDS.split()}
PREVIOUS_WORDS = 24  # words right before this piece that count as evidence
PREVIOUS_S = 15.0  # ... if they were said at most this long before it
AFTER_RUN = 8  # words looked at after the run for its last clause
CANDIDATES = 25
RIVAL = 0.85  # another verse that fits this well: not known which one he reads


@dataclass(frozen=True)
class Rule:
    """What is needed to say "he is reading this verse"."""

    words: int  # different telling words of the verse, in its order (with the words right before this piece)
    strength: float  # their rarity added up (natural log of verses in the Bible / verses with the word)
    share: float  # telling words of his run that are in the verse
    phrase: int  # words in a row exactly as in the verse (this tells reading from talking about the verse)
    bonus: float  # two verses with the same words: the more expected one wins


# Tuned on the service of 2026-12-20, checked on 11-29, 12-06 and two recorded sermons (tests/unit/test_reading_en.py).
RULES = {
    "announced": Rule(3, 8.0, 0.7, 3, 1.5),  # its number was just said
    "next": Rule(2, 8.0, 0.75, 4, 1.4),  # the same verse or its neighbour was read in the last minute
    "open": Rule(3, 12.0, 0.75, 4, 1.15),  # its chapter was named or read in the last 15 minutes
    "anywhere": Rule(6, 24.0, 0.8, 5, 1.0),  # nothing said about it
}
EDGE_WORDS = 4
JUMP = 0.04  # cost of every word of the verse left out: "refuse" here rather than the same word two clauses on
LOOSE = 3
LONG_PHRASE = 6
SKIPPED = 8  # words of the verse left out in the middle
LINKED = 0.08  # a Russian and an English word go together (noise is below 0.05)
HALF_READ = 0.4  # a clause with one of his words: at least this much of it was said
PARTLY = 0.25  # more than this of a clause was not said: the translator is told which words
SURE_WORDS, SURE_SHARE = 5, 0.85  # so many telling words in this piece alone: other translations word it differently
NEXT_ALL_WORDS = 4  # "Because you are sons," (Gal 4:6): every word of a short piece, in order, in the expected verse


@dataclass
class Reading:
    """A verse (or a part of it) read in this piece."""

    book: str
    chapter: int
    verse: int
    tier: str  # key of RULES
    words: int
    strength: float
    share: float
    phrase: int
    own: int  # telling words of the verse in this piece
    score: float
    places: frozenset[int]  # which words of this piece
    edition: int  # which English text he follows best ...
    part: tuple[int, int]  # ... and which of its words he said in this piece (first, last + 1)
    length: int  # words of that English text
    loose: tuple[bool, bool]  # one to three other words of his stand right before / after the run in this piece

    @property
    def span(self) -> tuple[float, float]:
        """Where in the verse he read (0 = its start, 1 = its end)."""
        return self.part[0] / self.length, self.part[1] / self.length

    @property
    def key(self) -> Key:
        return self.book, self.chapter, self.verse


_TODAY: dict[str, str] = {"thee": "you", "thou": "you", "ye": "you", "thy": "your", "thine": "your", "hath": "has",
          "unto": "to", "doth": "does", "shalt": "shall", "begat": "begot", "spake": "spoke", "ghost": "spirit",
          "emmanuel": "immanuel"}  # fmt: skip


_SHORT = [(re.compile(r"\bcan't\b"), "cannot"), (re.compile(r"\bwon't\b"), "will not"), (re.compile(r"n't\b"), " not"),
          (re.compile(r"'re\b"), " are"), (re.compile(r"'ll\b"), " will"), (re.compile(r"'ve\b"), " have")]  # fmt: skip


def tokens(text: str) -> list[str]:
    """Every word by its first letters; old forms of the KJV as today's, "don't" as "do not"."""
    text = text.lower().replace("ё", "е").replace("’", "'")
    if "'" in text:
        for short, full in _SHORT:
            text = short.sub(full, text)
    return [(_TODAY.get(w) or w)[:STEM] for w in _WORD.findall(text)]


def _tells(w: str) -> bool:
    return len(w) >= 3 and w not in COMMON


def _weight(w: str) -> float:
    return 1.0 if _tells(w) else 0.3 if len(w) >= 3 else 0.15


def _follow(said: list[str], text: list[str]) -> list[tuple[int, int]]:
    """(place in `said`, place in `text`) of the words he said in the order of the verse: the most telling words,
    and words that stand next to each other in both rather than the same words scattered."""
    n = len(text)
    best = [[0.0] * (n + 1)]  # best value up to here
    met = [[0.0] * (n + 1)]  # ... with these two words matched (0 = not the same word)
    for w in said:
        up, up_met = best[-1], met[-1]
        row, row_met = [0.0], [0.0]
        value = _weight(w)
        for k, x in enumerate(text):
            m = value + max(up[k], up_met[k] + 0.3 if up_met[k] else 0.0) if x == w else 0.0
            row_met.append(m)
            row.append(max(up[k + 1], row[k] - JUMP, m, 0.0))
        best.append(row)
        met.append(row_met)
    out: list[tuple[int, int]] = []
    i = len(said)
    k = max(range(n + 1), key=lambda x: best[i][x])
    joined = False
    while i and k and best[i][k] > 0:
        if met[i][k] and (joined or met[i][k] >= best[i][k]):
            out.append((i - 1, k - 1))
            joined = bool(met[i - 1][k - 1]) and met[i - 1][k - 1] + 0.3 >= best[i - 1][k - 1]
            i, k = i - 1, k - 1
        elif best[i - 1][k] >= best[i][k]:
            i -= 1
        else:
            k -= 1
    return out[::-1]


class EnglishReadingFinder:
    def __init__(self, english: EnglishBible, synodal: SynodalBible) -> None:
        self.english, self.synodal = english, synodal
        self.ready = False
        self._lock = threading.Lock()
        self._keys: list[Key] = []
        self._number: dict[Key, int] = {}
        self._texts: list[list[list[str]]] = []  # per verse: the words of each edition
        self._post: dict[str, np.ndarray] = {}  # English word stem -> verses with it
        self._post_ru: dict[str, np.ndarray] = {}  # Russian word stem -> the same (English-numbered) verses
        self._links: OrderedDict[tuple[Key, int], np.ndarray] = OrderedDict()

    def build(self) -> None:
        with self._lock:
            if self.ready:
                return
            by: dict[Key, list[list[str]]] = {}
            same: dict[str, str] = {}  # one copy of each word in memory
            editions = [self.english.all_verses()]
            if self.english.active != "kjv":
                editions.append(self.english.kjv.all_verses())
            for edition in editions:
                for v in edition:
                    words = [same.setdefault(w, w) for w in tokens(v.text)]
                    by.setdefault((v.book, v.chapter, v.verse), []).append(words)
            russian = {(v.book, v.chapter, v.verse): v.text for v in self.synodal.all_verses()}
            post: dict[str, list[int]] = defaultdict(list)
            post_ru: dict[str, list[int]] = defaultdict(list)
            for i, (key, texts) in enumerate(by.items()):
                for w in {w for t in texts for w in t if len(w) >= 3}:
                    post[w].append(i)
                for w in {w for s in to_synodal(*key) for w in tokens(russian.get(s, "")) if len(w) >= 3}:
                    post_ru[w].append(i)
            self._keys, self._texts = list(by), list(by.values())
            self._number = {k: i for i, k in enumerate(self._keys)}
            self._post = {w: np.array(ids, dtype=np.int32) for w, ids in post.items()}
            self._post_ru = {w: np.array(ids, dtype=np.int32) for w, ids in post_ru.items()}
            self.ready = True

    def _rarity(self, w: str) -> float:
        ids = self._post.get(w)
        return math.log(len(self._keys) / len(ids)) if ids is not None else 0.0

    def _match(self, i: int, words: list[str], start: int, tier: str,
               breaks: list[int]) -> Reading | None:  # fmt: skip
        """The best run of `words` in verse i. words[start:] is this piece, the words before it are older.
        breaks: places where a new sentence may begin."""
        texts = self._texts[i]
        verse = {w for t in texts for w in t}
        best = cur = 0.0
        first = a = b = 0
        for j, w in enumerate(words):
            if cur <= 0:
                cur, first = 0.0, j
            if w in verse:
                cur += 1.0 if _tells(w) else 0.2
                if j >= start and cur > best:
                    best, a, b = cur, first, j + 1
            else:
                cur -= 1.1 if _tells(w) else 0.2
        if not best:
            return None
        rule = RULES[tier]
        run = words[a : b + AFTER_RUN]
        if tier in ("open", "anywhere") and len({w for w in run if _tells(w) and w in verse}) < rule.words:
            return None
        edition, pairs = max(((n, _follow(run, t)) for n, t in enumerate(texts)),
                             key=lambda x: sum(_weight(run[p]) for p, _ in x[1]))  # fmt: skip
        pairs = self._blocks([(a + p, k) for p, k in pairs], words, b)
        here = [(p, k) for p, k in pairs if p >= start]
        if not here:
            return None
        phrase = length = 0
        for n, (p, k) in enumerate(pairs):
            length = length + 1 if n and pairs[n - 1] == (p - 1, k - 1) else 1
            if p >= start:
                phrase = max(phrase, length)
        mine = [w for w in words[max(here[0][0], start) : here[-1][0] + 1] if _tells(w)]
        share = sum(w in verse for w in mine) / len(mine) if mine else 0.0
        matched = {words[p] for p, _ in pairs if _tells(words[p])}
        own = {words[p] for p, _ in here if _tells(words[p])}
        if phrase >= LONG_PHRASE:  # no doubt about the verse: count what only the other English text has, too
            matched |= {w for w in words[a:b] if _tells(w) and w in verse}
        strength = sum(self._rarity(w) for w in matched)
        ok = (len(matched) >= rule.words and strength >= rule.strength and share >= rule.share and bool(own)
              and (phrase >= rule.phrase or (len(own) >= SURE_WORDS and share >= SURE_SHARE)))  # fmt: skip
        if not ok and tier in ("next", "announced") and phrase >= NEXT_ALL_WORDS and own:
            # short everyday words say it, too: every word of a short piece, or nearly every word of a longer run
            ok = len(here) >= len(words) - start - 1 or (
                len(own) >= 2 and len(here) >= LONG_PHRASE and len(here) >= 0.75 * (here[-1][0] - here[0][0] + 1)
            )
        if not ok and tier in ("next", "announced") and phrase >= 3 and len(own) >= 4:
            # "since we are receiving a kingdom which cannot be shaken" (Hebrews 12:28), half ESV and half KJV
            ok = strength >= rule.strength and share >= 0.8
        if not ok and tier in ("next", "announced") and phrase >= 3 and len(own) >= 2 and len(words) - start >= 6:
            # a whole sentence of it, worded a little differently ("See that you do not refuse him who speaks.",
            # KJV "See that ye refuse not him that speaketh", Hebrews 12:25)
            said = sum(_weight(w) for w in words[start:] if w in verse)
            ok = share >= SURE_SHARE and said >= 0.8 * sum(map(_weight, words[start:]))
        if not ok or (len(own) <= 2 and self._goes_his_own_way(i, words, here[-1][0] + 1, breaks)):
            return None
        score = (sum(self._rarity(w) for w in own) + phrase + 0.25 * strength) * share * rule.bonus
        return Reading(*self._keys[i], tier, len(matched), strength, share, phrase, len(own), score,
                       frozenset(p - start for p, _ in here), edition, (here[0][1], here[-1][1] + 1),
                       len(texts[edition]),
                       (0 < here[0][0] - start <= LOOSE, 0 < len(words) - 1 - here[-1][0] <= LOOSE))  # fmt: skip

    def _goes_his_own_way(self, i: int, words: list[str], after: int, breaks: list[int]) -> bool:
        """A few words of the verse, then his own in the same sentence: "If we would judge ourselves honestly, we
        would come to the table humbly." (words of the verses around it are not his own)."""
        near = {w for n in (i - 1, i, i + 1) if 0 <= n < len(self._texts) for t in self._texts[n] for w in t}
        end = min((b for b in breaks if b >= after), default=len(words))
        return len({w for w in words[after:end] if _tells(w) and w not in near}) >= 2

    @staticmethod
    def _blocks(pairs: list[tuple[int, int]], words: list[str], end: int) -> list[tuple[int, int]]:
        """Without stray words: kept are words in a row with a telling one among them, and any 3 in a row. After the
        run itself (`end`), only 3 in a row ("…which is translated, | God with us")."""
        blocks: list[list[tuple[int, int]]] = []
        for p, k in pairs:
            if blocks and blocks[-1][-1] == (p - 1, k - 1):
                blocks[-1].append((p, k))
            else:
                blocks.append([(p, k)])
        kept = [x for x in blocks if len(x) >= 3 or (x[0][0] < end and any(_tells(words[p]) for p, _ in x))]
        # he skipped a part of the verse: the longer side ("Enoch was … commended as having pleased God", Hebrews 11:5)
        parts: list[list[tuple[int, int]]] = []
        for x in kept:
            if parts and (x[0][1] - parts[-1][-1][1]) - (x[0][0] - parts[-1][-1][0]) <= SKIPPED:
                parts[-1] += x
            else:
                parts.append(list(x))
        return max(parts, key=lambda x: sum(_weight(words[p]) for p, _ in x), default=[])

    def find(self, spoken: str, before: list[str] | None = None, announced: Iterable[Key] = (),
             read: Mapping[Key, float] | None = None, open_chapters: Iterable[tuple[str, int]] = (),
             anywhere: bool = True) -> list[Reading]:  # fmt: skip
        """Verses read in `spoken`, in the order he read them.

        before: tokens() of the words right before it. announced: verses named just now. read: verses read in the last
        minute. open_chapters: chapters named or read lately, the most recent first."""
        self.build()
        piece = tokens(spoken)
        telling = {w for w in piece if _tells(w)}
        if not telling:
            return []
        before = (before or [])[-PREVIOUS_WORDS:]
        words, start = before + piece, len(before)
        breaks = [start + len(tokens(spoken[: m.start()])) for m in _NEW_SENTENCE.finditer(spoken)]
        lists = [ids for w in {w for w in words if _tells(w)} if (ids := self._post.get(w)) is not None]
        if not lists:
            return []
        hits = np.bincount(np.concatenate(lists), minlength=len(self._keys))
        tiers: dict[int, str] = {}
        for key in announced:
            if (i := self._number.get(key)) is not None:
                tiers[i] = "announced"
        for book, chapter, verse in read or ():
            for v in (verse, verse + 1, verse - 1):
                if (i := self._number.get((book, chapter, v))) is not None:
                    tiers.setdefault(i, "next")
        order: dict[tuple[str, int], int] = {}
        for n, (book, chapter) in enumerate(open_chapters):
            order[(book, chapter)] = n
            v = 1
            while (i := self._number.get((book, chapter, v))) is not None:
                if hits[i] >= 2:
                    tiers.setdefault(i, "open")
                v += 1
        if anywhere and len(telling) >= 2:
            top = np.argpartition(-hits, CANDIDATES)[:CANDIDATES]
            for i in top.tolist():
                if hits[i] >= RULES["anywhere"].words:
                    tiers.setdefault(i, "anywhere")
        found = [
            r for i, tier in tiers.items() if hits[i] and (r := self._match(i, words, start, tier, breaks)) is not None
        ]
        have = {r.key for r in found}
        for r in list(found):  # he reads several verses in one piece: the neighbours of each need fewer words
            for v in (r.verse - 1, r.verse + 1):
                i = self._number.get((r.book, r.chapter, v))
                if i is None or tiers.get(i) in ("next", "announced") or (r.book, r.chapter, v) in have:
                    continue
                if (near := self._match(i, words, start, "next", breaks)) is not None:
                    found.append(near)
                    have.add(near.key)
        found.sort(key=lambda r: (-round(r.score, 3), order.get((r.book, r.chapter), 99), r.verse))
        out: list[Reading] = []
        used: set[int] = set()
        for r in found:
            if len(r.places - used) * 2 <= len(r.places):  # these words are already another verse's
                continue
            if r.tier == "anywhere" and any(
                x is not r and (x.book, x.chapter) != (r.book, r.chapter) and x.score >= RIVAL * r.score
                and len(x.places & r.places) * 2 > len(r.places) for x in found
            ):  # fmt: skip
                used |= r.places
                continue
            out.append(r)
            used |= r.places
        return sorted(out, key=lambda r: min(r.places))

    # --- which part of the Synodal verse ---

    def _link(self, key: Key, edition: int, russian: list[str]) -> np.ndarray:
        """How surely each Russian word of the Synodal verse goes with each word of this English text: how often the
        two stand in the same verse of the Bible, this one not counted (a rare word would go with everything in it)."""
        if (key, edition) not in self._links:
            english = self._texts[self._number[key]][edition]
            marks = np.zeros((len(english), len(self._keys)), dtype=bool)
            size = np.ones(len(english))
            for n, w in enumerate(english):
                if (ids := self._post.get(w)) is not None:
                    marks[n, ids] = True
                    size[n] = len(ids)
            out = np.zeros((len(russian), len(english)))
            for n, w in enumerate(russian):
                if (ids := self._post_ru.get(w)) is not None and w != "есть":  # «есть» is both "is" and "to eat"
                    out[n] = np.maximum(marks[:, ids].sum(axis=1) - 1, 0) / np.sqrt(size * len(ids))
            self._links[(key, edition)] = out
            while len(self._links) > 200:
                self._links.popitem(last=False)
        return self._links[(key, edition)]

    def synodal_part(self, r: Reading, text: str) -> tuple[str, str]:
        """(the clauses of the Synodal verse `text` he read in this piece, in one run; the English words of them he did
        NOT say, when a clause was read only half). ("", "") when it cannot be told which clauses he read."""
        english = self._texts[self._number[r.key]][r.edition]
        first, last = r.part
        # he said something else for the one telling word left at the start or the end of the verse: misheard ("no room
        # for them in the end"), not unread
        if r.loose[0] and sum(_tells(w) for w in english[:first]) <= 1 and first <= EDGE_WORDS:
            first = 0
        if r.loose[1] and sum(_tells(w) for w in english[last:]) <= 1 and len(english) - last <= EDGE_WORDS:
            last = len(english)
        if (first, last) == (0, len(english)):
            return text, ""
        clauses = [c for c in re.split(r"(?<=[,;:.!?])\s+", text) if c]
        words = [(n, w) for n, c in enumerate(clauses) for w in tokens(c)]
        links = self._link(r.key, r.edition, [w for _, w in words])
        if links.shape != (len(words), len(english)):
            return "", ""
        # both languages tell it in about the same order: of two "born" the nearer one counts
        where_ru = (np.arange(len(words)) + 0.5) / len(words)
        where_en = (np.arange(len(english)) + 0.5) / len(english)
        links = links * np.maximum(0.2, 1 - 1.2 * np.abs(where_ru[:, None] - where_en[None, :]))
        clause = np.array([n for n, _ in words])
        goes_with = links.argmax(axis=1)
        sure = links.max(axis=1) * np.array([1.0 if _tells(english[k]) else 0.2 for k in goes_with])
        inside = (goes_with >= first) & (goes_with < last)
        # a rare word that goes with nothing: by its place in the verse
        alone = (links.max(axis=1) == 0) & np.array([len(w) == STEM for _, w in words])
        inside[alone] = ((where_ru >= first / len(english)) & (where_ru < last / len(english)))[alone]
        sure[alone] = LINKED
        # his telling words, each in the clause it fits best: a clause with one of them was read, if only half
        mine = [k for k in range(first, last) if _tells(english[k])]
        best_in = [int(clause[links[:, k].argmax()]) for k in mine if links[:, k].max() >= LINKED]
        value, partly = [], set()
        for n in range(len(clauses)):
            yes, no = float(sure[inside & (clause == n)].sum()), float(sure[~inside & (clause == n)].sum())
            half = n in best_in and yes >= HALF_READ * no
            if no >= PARTLY * yes:
                partly.add(n)
            value.append(max(yes - no, 0.3 * yes) if half else yes - no)
        best = cur = -1e9
        a = b = start = 0
        for n, v in enumerate(value):
            if cur <= 0:
                cur, start = 0.0, n
            cur += v - 0.005  # a clause that tells nothing stays only between two he read
            if cur > best:
                best, a, b = cur, start, n + 1
        # a clause at the edge with only a small word in common, whose place in the verse he has not reached (or left)
        middle = [float(where_ru[clause == n].mean()) if (clause == n).any() else 0.5 for n in range(len(clauses))]
        while (b - a > 1 and b - 1 not in best_in and value[b - 1] < 2 * LINKED
               and middle[b - 1] > last / len(english)):  # fmt: skip
            b -= 1
        while b - a > 1 and a not in best_in and value[a] < 2 * LINKED and middle[a] < first / len(english):
            a += 1
        # read from the first word or to the last one: the small clause there, too («к Деве, обрученной мужу…»)
        while a > 0 and first == 0 and abs(value[a - 1]) < LINKED:
            a -= 1
        while b < len(value) and last == len(english) and (abs(value[b]) < LINKED or (
                b == len(value) - 1 and len(tokens(clauses[b])) <= 2)):  # fmt: skip
            b += 1
        if float(sure[inside & (clause >= a) & (clause < b)].sum()) < LINKED or sum(
            a <= n < b for n in best_in
        ) * 2 < len(best_in):
            return "", ""
        unread = [int(k) for k, n, s in zip(goes_with, clause, sure, strict=True)
                  if a <= n < b and n in partly and not first <= k < last and s >= LINKED
                  and _tells(english[k])]  # fmt: skip
        edges = [english[min(unread) : first] if unread and min(unread) < first else [],
                 english[last : max(unread) + 1] if unread and max(unread) >= last else []]  # fmt: skip
        raw = self._raw(r.key, r.edition)
        if len(raw) != len(english):
            unread = []
        said = [" ".join(raw[min(unread) : first]), " ".join(raw[last : max(unread) + 1])] if unread else ["", ""]
        skipped = [t for t, e in zip(said, edges, strict=True) if sum(_tells(w) for w in e) >= UNREAD_EDGE_WORDS]
        return " ".join(clauses[a:b]).strip(" -"), " / ".join(f'"{t}"' for t in skipped)

    def _raw(self, key: Key, edition: int) -> list[str]:
        texts = [self.english.verses(*key, key[2]), self.english.kjv.verses(*key, key[2])]
        return re.findall(r"[A-Za-z]+", [t[0].text for t in texts if t][edition])


def go_on(part: str, before: str) -> str:
    """`part` without the clauses just spoken at the end of `before`, when he reads on in the same verse: two pieces
    can meet in the middle of a clause («…не избегли наказания, | то тем более не избежим мы…», Hebrews 12:25)."""
    clauses = [c for c in re.split(r"(?<=[,;:.!?])\s+", part) if c]
    while len(clauses) > 1 and before.rstrip().endswith(clauses[0]):
        clauses.pop(0)
    return " ".join(clauses)


_shared: dict[tuple[str, str, str], EnglishReadingFinder] = {}
_shared_lock = threading.Lock()


def shared_finder(english: EnglishBible, synodal: SynodalBible) -> EnglishReadingFinder:
    """One index for the whole app (the local translator and Precision run side by side)."""
    imported = ""
    if english.active != "kjv" and english.imported is not None:  # imported again while the app runs: a new index
        imported = f"{english.imported.db_path} {english.imported.db_path.stat().st_mtime_ns}"
    key = (imported, str(english.kjv.source), str(synodal.source))
    with _shared_lock:
        return _shared.setdefault(key, EnglishReadingFinder(english, synodal))
