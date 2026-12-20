"""Translation prompt construction and glossary matching.

The prompt encodes the owner's non-negotiable translation rules (P1-P11):
translate everything, never summarize/add/comment, preserve negation,
conditions, questions, numbers, names, attribution and doctrine.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from churchtranslate.paths import bundled_data

GLOSSARY_PATH = bundled_data("glossary", "en_ru_starter.json")

SYSTEM_RULES = """You are a professional simultaneous interpreter for a Christian church. You translate the pastor's sermon from English into Russian for Russian-speaking listeners.

Translate the CURRENT segment completely and faithfully:
- Translate every statement, name, number, statistic, place, question and example. Never summarize, shorten, skip, or merge away content.
- Never add explanations, commentary, greetings or anything the pastor did not say. Never change doctrinal meaning.
- Keep every negation (not, never, no, nothing) and every condition (if, unless, whether) exactly.
- Keep questions as questions and rhetorical questions as rhetorical.
- Keep who is speaking: quotations, Scripture quoted by the pastor, and words attributed to others.
- Keep numbers as digits (82 percent -> 82 процента; 340,000 -> 340 000).
- Keep every Bible reference (book, chapter, verse). When Synodal numbers are given below, use them; otherwise keep the numbers as spoken.
- When the pastor quotes or paraphrases Scripture, translate his actual words; do not replace them with a different verse.
- Use natural Russian word order and grammar. Translate idioms by their meaning.
- Address the congregation with «вы». Use the glossary terms below where they fit the context.
- Capitalize pronouns referring to God, as the Synodal Bible does (Он, Его, Него, Ему, Свой, Сам).
- Pronouns referring to people stay lowercase, even next to God's name: "and he was not, for the Lord took him" (Enoch) -> «и не стало его, потому что Господь взял его».
- When the pastor quotes what someone would say, start the quotation with the words he quotes; never add «Что» at its start unless he says "what": "you would say, well, we worship God" -> «вы бы сказали: «Ну, мы поклоняемся Богу»».
- Intentional repetition for emphasis must be kept. Accidental stutters from speech recognition (e.g. "the the", "I could I could") may be translated once.
- Hesitation is not content: never write «э-э», «эм», «мм». Leave out "you know", "I mean", "like", "kind of" and "so" only when they are filler; keep them when they carry meaning ("do you know why?" -> «знаете, почему?», "like a lamb" -> «как агнец»).
- The speech-recognition text may lack punctuation; punctuate the Russian naturally.

Output ONLY the Russian translation of the CURRENT segment. No quotes, no notes, no English."""


@dataclass
class GlossaryEntry:
    en: str
    ru: str
    category: str = ""
    notes: str = ""
    alternatives: list[dict] = field(default_factory=list)
    pattern: re.Pattern[str] | None = None


def _entry(e: dict) -> GlossaryEntry:
    ge = GlossaryEntry(
        en=str(e["en"]), ru=str(e["ru"]), category=str(e.get("category") or ""),
        notes=str(e.get("notes") or ""), alternatives=list(e.get("alternatives") or []),
    )  # fmt: skip
    # whole-word, case-insensitive, allow simple plural/possessive endings
    ge.pattern = re.compile(rf"\b{re.escape(ge.en)}(?:s|es|'s)?\b", re.IGNORECASE)
    return ge


@lru_cache(maxsize=4)
def load_glossary(path: str = str(GLOSSARY_PATH)) -> list[GlossaryEntry]:
    """A glossary JSON file (the bundled starter). The live app uses active_glossary()."""
    return [_entry(e) for e in json.loads(Path(path).read_text("utf-8"))["entries"]]


_active: tuple[Path, int, list[GlossaryEntry]] | None = None


def active_glossary() -> list[GlossaryEntry]:
    """The church's current glossary version (Glossary screen). Re-read only when the version changes."""
    global _active  # noqa: PLW0603 - small cache keyed by database and version
    from churchtranslate.glossary.store import glossary_store  # noqa: PLC0415 - avoids an import cycle

    store = glossary_store()
    version = store.version()
    if _active is None or _active[:2] != (store.db_path, version):
        _, terms = store.current()
        _active = (store.db_path, version, [_entry(asdict(t)) for t in terms])
    return _active[2]


def relevant_terms(text: str, glossary: list[GlossaryEntry]) -> list[GlossaryEntry]:
    found = [g for g in glossary if g.pattern and g.pattern.search(text)]
    # prefer longer phrases ("Ark of the Covenant" over "covenant")
    found.sort(key=lambda g: -len(g.en))
    kept: list[GlossaryEntry] = []
    for g in found:
        if not any(g.en.lower() in k.en.lower() for k in kept):
            kept.append(g)
    return kept


def glossary_block(terms: list[GlossaryEntry]) -> str:
    if not terms:
        return ""
    lines = []
    for g in terms:
        line = f"- {g.en} = {g.ru}"
        if g.alternatives:
            line += "; " + "; ".join(f"or {a['ru']} ({a['when']})" for a in g.alternatives)
        if g.notes:
            line += f" — {g.notes}"
        lines.append(line)
    return "Glossary:\n" + "\n".join(lines)


# Hesitation sounds (owner 2026-12-06: "can we not translate things like um"): removed from the text the translator
# gets, never from the saved English source (rule 1). Real words are never matched ("Ah, Lord God" stays).
_HESITATION = re.compile(r"(?<![\w'’-])(?:u+h+m*|u+m+|e+r+m*|h+m+|m{2,})(?![\w'’-])[,.…]*\s*", re.I)


def without_hesitation(text: str) -> str:
    out = re.sub(r"\s{2,}", " ", _HESITATION.sub("", text)).strip()
    return out or text  # a piece that is only "um" stays as it is (nothing else to translate)


# Accidental restarts (owner 2026-12-20: "I want, I want to look" was spoken «я хочу, я хочу рассмотреть»): said once
# to the translator; the saved English keeps them (rule 1). Deliberate repeats stay: only phrases that break off on a
# small word are touched, and only when the second copy goes straight on ("holy, holy, holy", "My God, my God, why" and
# "he is risen, he is risen" are never matched).
_SMALL = (
    r"(?:i|we|he|she|it|they|you|a|an|the|to|of|in|on|at|by|for|from|with|and|but|or|so|if|when|as|this|my|your|his|"
    r"her|our|their|is|are|was|were|i'm|we're|they're|he's|she's|it's|i've|we've|they've|you're|let's|would|could|"
    r"through|about|into)"
)
_BREAK_OFF = rf"(?:{_SMALL}|want|don't|can't|didn't|doesn't|think|did|do|will|can|have|had|that)"
_ONE_AGAIN = re.compile(rf"(?<![\w'])({_SMALL})(?:(?:,|\.\.\.|…)?\s+\1)+(?=\s+[\w'])", re.I)
_THAT_AGAIN = re.compile(r"(?<![\w'])(that)(?:,\s+\1)+(?=,?\s+[\w'])", re.I)
_PHRASE_AGAIN = re.compile(rf"(?<![\w'])((?:[\w']+\s+){{1,3}}{_BREAK_OFF}),?\s+\1(?=\s+[\w'])", re.I)


def without_restarts(text: str) -> str:
    out = text.replace("’", "'")
    for rx in (_PHRASE_AGAIN, _ONE_AGAIN, _THAT_AGAIN):
        out = rx.sub(r"\1", out)
    return out if out != text.replace("’", "'") else text


def build_messages(
    current_en: str,
    history: list[tuple[str, str]],
    glossary: list[GlossaryEntry] | None = None,
    topic: str | None = None,
    scripture: str = "",
    heard_too: str | None = None,
) -> list[dict[str, str]]:
    """history: recent (english, russian) pairs, oldest first. Context only — not to be re-translated."""
    glossary = active_glossary() if glossary is None else glossary
    terms = relevant_terms(current_en + " " + " ".join(e for e, _ in history[-1:]), glossary)
    parts = []
    if topic:
        parts.append(f"Sermon topic: {topic}")
    if history:
        ctx = "\n".join(f"EN: {e}\nRU: {r}" for e, r in history)
        parts.append(f"Previous segments (context only, already translated — do NOT translate again):\n{ctx}")
    g = glossary_block(terms)
    if g:
        parts.append(g)
    if scripture:
        parts.append(scripture)
    parts.append(f"CURRENT segment to translate:\n{without_restarts(without_hesitation(heard_too or current_en))}")
    return [{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": "\n\n".join(parts)}]


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_output(text: str) -> str:
    """Strip reasoning blocks/wrapping a model may emit. Never alters the translation itself."""
    text = _THINK.sub("", text).strip()
    for prefix in ("RU:", "Russian:", "Перевод:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if len(text) >= 2 and text[0] in '«"' and text[-1] in '»"' and text.count(text[0]) == 1:
        text = text[1:-1].strip()
    return text
