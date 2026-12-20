"""Second opinion for option B's hearing (owner 2026-11-29: wrong meanings in the live service).

The paid recognizer wrote "And as God came up behind me" for "this guy came up behind me" in all six replayed setups
(with and without the church word list); the free local recognizer, which runs anyway, heard "this guy". Where the two
differ, the translator is shown both. The stored source text stays what the paid recognizer heard (rule 1)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

MARGIN_S = 1.5  # word times of the two recognizers differ a little
MAX_WORDS = 4  # longer differences are another stretch of speech, not another hearing of these words
MIN_SAME = 0.6  # below this the local one heard something else (music loops, another stretch): not shown
# Only differences that turn the meaning round are shown: a holy word or a negation one of them did not hear. Marking
# every difference (tried first) cost 0.5 s a sentence and made Claude worse on harmless ones.
WEIGHTY = [
    {"god", "god's", "lord", "lord's", "jesus", "christ", "fatherless", "godless", "psalm", "psalms", "sin", "satan"},
    {"not", "no", "never", "lest", "nor", "cannot", "can't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't",
     "wasn't", "weren't", "without", "nothing", "nobody", "none"},
]  # fmt: skip
_FILLER = {"uh", "um", "er", "ah", "oh", "a", "an", "the", "and", "so", "yeah"}
_CONTRACT = {"gonna": "going to", "gotta": "got to", "wanna": "want to", "let's": "let us", "that's": "that is",
             "it's": "it is", "don't": "do not", "i'm": "i am", "we're": "we are", "you're": "you are",
             "he's": "he is", "we've": "we have", "i've": "i have"}  # fmt: skip


_MARK = re.compile(r"\{([^{}]*) / ([^{}]*)\}")


def marked(text: str) -> bool:
    return _MARK.search(text) is not None


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower().replace("’", "'"))


def _core(words: list[str]) -> list[str]:
    out: list[str] = []
    for w in words:
        out += [x for x in _CONTRACT.get(w, w).split() if x not in _FILLER and not x.isdigit()]
    return [w for i, w in enumerate(out) if i == 0 or out[i - 1] != w]  # stutters


def second_hearing(
    text: str,
    start_s: float,
    end_s: float,
    words: list[tuple[str, float, float]],
    before: tuple[str, float] = ("", 0.0),
) -> str | None:
    """`text` with {paid / local} where the local recognizer heard other words in their place, or None when it has
    none, agrees, or heard something else entirely. `before` = (text, start) of the piece before: aligned together, so
    the words at the seam are compared with the right ones and a neighbour's words never slip in. Words only one of
    them heard are not marked: those are stutters and
    seams far more often than meanings."""
    prev = [w for w in before[0].split() if _norm(w)]
    mine = [w for w in text.split() if _norm(w)]
    from_s = (before[1] if prev else start_s) - MARGIN_S
    near = [w.strip() for w, a, b in words if b > from_s and a < end_s + MARGIN_S and _norm(w)]
    n = len(prev)
    a, b = [_norm(w) for w in [*prev, *mine]], [_norm(w) for w in near]
    if len(mine) < 4 or len(b) < 4:
        return None
    ops = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    same = sum(i2 - max(i1, n) for op, i1, i2, _j1, _j2 in ops if op == "equal" and i2 > n)
    if same / len(mine) < MIN_SAME:
        return None
    out: list[str] = []
    any_mark = False
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if i2 <= n:
            continue
        first, second = mine[max(i1, n) - n : i2 - n], near[j1:j2]
        one, two = _core([_norm(w) for w in first]), _core([_norm(w) for w in second])
        # "Hundred percent not human" for "100% human" (live 2026-12-20): numbers are left out of `one`/`two`, so this
        # replaced stretch looked empty on one side. A negation that one of them simply lacks is NOT marked: replayed on
        # 1197 lines, 7 of 7 such marks were the local one missing a "not" or a stutter.
        number = any(ch.isdigit() for w in (*first, *second) for ch in w)
        differ = (
            op == "replace" and 0 < k < len(ops) - 1 and i1 >= n
            and max(len(first), len(second)) <= MAX_WORDS
            and ((one and two) or number) and one != two
            and any(bool(set(one) & w) != bool(set(two) & w) for w in WEIGHTY)
        )  # fmt: skip
        if differ:
            out.append("{" + " ".join(first) + " / " + " ".join(second) + "}")
            any_mark = True
        else:
            out += first
    return " ".join(out) if any_mark else None
