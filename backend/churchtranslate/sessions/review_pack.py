"""Manual review with any AI chat the operator chooses (step 14, AI3) — no automation, no accounts, no cookies.

1. The operator downloads a review pack (plain text): instructions + every sentence pair, numbered.
2. They paste it into Claude, ChatGPT or give it to a person — by hand, their own decision.
3. They paste the reply back. We only read JSON objects {"n": 12, "ru": "...", "why": "..."}; everything else
   in the reply is ignored. A preview shows every change; applying adds revisions (author "reviewer-import").
   The English source is never touched; the model's Russian stays in the history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from churchtranslate.contracts import Revision, ThoughtTranslation

AUTHOR = "reviewer-import"

INSTRUCTIONS = """You are reviewing a live English → Russian interpretation of a church sermon.
Each item has a number (n), the English the pastor said (EN) and the Russian listeners received (RU).

Check every RU against its EN. Report ONLY items whose Russian is wrong: a changed meaning, something left out,
something added, a wrong name, number or Bible reference, or Russian that a native speaker would not understand.
Do not rewrite for style. Bible quotations should follow the Russian Synodal translation.

Answer with one JSON object per line and nothing else, for example:
{"n": 12, "ru": "the corrected Russian sentence", "why": "short reason in English"}
If everything is correct, answer: none
"""


def build_pack(session_name: str, thoughts: list[ThoughtTranslation]) -> str:
    lines = [f"# Review pack: {session_name}", "", INSTRUCTIONS, "---", ""]
    n = 0
    for t in thoughts:
        ru = t.effective_ru
        if t.status != "translated" or not ru:
            continue
        n += 1
        lines += [f"n={t.sequence}", f"EN: {' '.join(t.en_text.split())}", f"RU: {' '.join(ru.split())}", ""]
    if n == 0:
        lines.append("(This session has no translated sentences.)")
    return "\n".join(lines)


@dataclass
class Change:
    n: int
    thought_id: str | None
    en: str
    old: str
    new: str
    why: str
    problem: str | None = None  # why it will not be applied

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def parse_reply(text: str) -> list[dict]:
    """Every JSON object with "n" and "ru" anywhere in the reply (one per line, an array, or inside ``` fences)."""
    dec = json.JSONDecoder()
    found: list[dict] = []
    i = 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and "n" in obj and "ru" in obj:
            found.append(obj)
        i = end
    return found


def preview(reply: str, thoughts: list[ThoughtTranslation]) -> list[Change]:
    by_seq = {t.sequence: t for t in thoughts}
    out: list[Change] = []
    seen: set[int] = set()
    for obj in parse_reply(reply):
        try:
            n = int(obj["n"])
        except (TypeError, ValueError):
            continue
        new = " ".join(str(obj.get("ru") or "").split())
        why = " ".join(str(obj.get("why") or "").split())[:300]
        t = by_seq.get(n)
        if t is None:
            out.append(Change(n, None, "", "", new, why, "No sentence with this number in the session."))
            continue
        old = t.effective_ru or ""
        c = Change(n, t.thought_id, t.en_text, old, new, why)
        if n in seen:
            c.problem = "This number appears twice in the reply; only the first is used."
        elif not new:
            c.problem = "Empty correction."
        elif len(new) > 5000:
            c.problem = "Correction is too long."
        elif new == " ".join(old.split()):
            c.problem = "Same as the current Russian."
        seen.add(n)
        out.append(c)
    return out


def apply(changes: list[Change], thoughts: list[ThoughtTranslation]) -> list[ThoughtTranslation]:
    by_id = {t.thought_id: t for t in thoughts}
    touched = []
    for c in changes:
        if c.problem or c.thought_id is None:
            continue
        t = by_id[c.thought_id]
        reason = "Imported review" + (f": {c.why}" if c.why else "")
        t.revisions.append(Revision(author=AUTHOR, field="ru_text", old=t.effective_ru or "", new=c.new,
                                    reason=reason[:300]))  # fmt: skip
        touched.append(t)
    return touched
