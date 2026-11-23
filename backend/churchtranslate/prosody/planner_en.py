"""Expressive English speech for Russian → English (P12 step RE9): how the English voice should say an approved
translation, from how the Russian speaker said it.

The same rules as the Russian voice (planner.py, unchanged), mirrored:
- pace follows the speaker a little (-5 % / +6 %), never slower while the voice is behind;
- pauses between sentences only where the speaker really paused, shrinking while the voice is behind;
- loudness follows the speaker slightly (±1.5 dB);
- an English word is stressed only when the speaker stressed a Russian word AND its English counterpart is known from
  meaning («не …» → not/never, «только» → only, «никогда» → never, church glossary terms → their English term). No
  word-alignment guessing: a Russian stress without a sure English match is dropped and the reason recorded.
The words are exactly the approved English text: the plan changes how they are said, never what is said.
"""

from __future__ import annotations

import re
from typing import Any

from churchtranslate.prosody.analyze import Features, clean_word
from churchtranslate.prosody.planner import (
    BREAK_BEHIND_S,
    BREAK_MAX_S,
    BREAK_MIN_S,
    GAIN_MAX_DB,
    MAX_STRESS_PER_SENTENCE,
    PASTOR_PAUSE_S,
    RATE_MAX,
    RATE_MIN,
    Profile,
    SpeechPlan,
    Stress,
    _clamp,
    _find,
    split_sentences,
)

_NEG_RU = {"не", "ни", "нет", "никогда", "ничего", "ничто", "никто", "никого", "нельзя", "невозможно"}
_NEG_EN = re.compile(r"(?<!\w)(not|never|no|nothing|nobody|none|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|"
                     r"wasn't|weren't)(?!\w)", re.I)  # fmt: skip
# Russian word (stem) -> English pattern (meaning, not position)
_LEX_RU: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^только$|^лишь$"), r"only"), (re.compile(r"^всегда$"), r"always"),
    (re.compile(r"^никогда$"), r"never"), (re.compile(r"^(вс[её]|всех|всем|всеми|весь|вся)$"), r"all|everything|every"),
    (re.compile(r"^кажд"), r"every|each|everyone"), (re.compile(r"^невозможно$"), r"impossible"),
    (re.compile(r"^навсегда$"), r"forever"), (re.compile(r"^вечн"), r"eternal|everlasting|forever"),
    (re.compile(r"^должн"), r"must|should"), (re.compile(r"^да$"), r"yes"), (re.compile(r"^сегодня$"), r"today"),
    (re.compile(r"^(сейчас|теперь)$"), r"now"), (re.compile(r"^даром$"), r"freely|free"),
    (re.compile(r"^совершен"), r"perfect\w*"), (re.compile(r"^ничего$|^ничто$"), r"nothing"),
]  # fmt: skip


def _en_pattern(ru_word: str, glossary: list[Any]) -> tuple[str, str] | None:
    """(kind, English pattern) for a Russian word whose English counterpart is known from meaning."""
    w = clean_word(ru_word).replace("ё", "е")
    if w in _NEG_RU:
        return ("negation", "")
    for pat, en in _LEX_RU:
        if pat.search(w):
            return ("word", en)
    for g in glossary:  # RU→EN glossary terms (RE5): one-word Russian term, its English term
        ru = getattr(g, "ru", "")
        if len(ru.split()) != 1 or len(ru) < 4:
            continue
        stem = ru.lower().replace("ё", "е")[: max(4, len(ru) - 2)]
        en = re.sub(r"^(the|a|an)\s+", "", getattr(g, "en", ""), flags=re.I).strip()
        if w.startswith(stem) and en:
            return ("glossary", re.escape(en))
    return None


def _neg_span(sentence: str, taken: list[tuple[int, int]]) -> tuple[int, int] | None:
    for m in _NEG_EN.finditer(sentence):
        if not any(a < m.end() and m.start() < b for a, b in taken):
            return m.start(), m.end()
    return None


def plan_speech_en(profile: Profile, spoken_en: str, features: list[Features | None], gaps_s: list[float],
                   voice_behind: bool, glossary: list[Any] | None = None) -> SpeechPlan:  # fmt: skip
    """As planner.plan_speech, for English text from Russian source sentences."""
    sentences = split_sentences(spoken_en) or [spoken_en]
    plan = SpeechPlan(profile, sentences, breaks_s=[0.0] * (len(sentences) - 1))
    if profile == "natural":
        return plan
    feats = [f for f in features if f is not None and f.confidence >= 0.4]
    if not feats:
        plan.reasons.append("no measured delivery for this sentence: spoken plainly")
    rel = [f.rate_rel for f in feats if f.rate_rel is not None]
    if rel:
        words = sum(f.words for f in feats if f.rate_rel is not None)
        r = sum(f.rate_rel * f.words for f in feats if f.rate_rel is not None) / max(words, 1)
        plan.rate = _clamp(1 + 0.4 * (r - 1), RATE_MIN, RATE_MAX)
        if voice_behind and plan.rate < 1.0:
            plan.rate = 1.0
            plan.reasons.append("speaker slowed down, but the voice is behind: normal pace kept")
    en = [f.energy_rel_db for f in feats if f.energy_rel_db is not None]
    if en:
        plan.gain_db = _clamp(0.3 * sum(en) / len(en), -GAIN_MAX_DB, GAIN_MAX_DB)
    if len(sentences) > 1 and gaps_s:
        same = len(gaps_s) == len(sentences) - 1
        for i in range(len(sentences) - 1):
            g = gaps_s[i] if same else sorted(gaps_s)[len(gaps_s) // 2]
            if g >= PASTOR_PAUSE_S:
                plan.breaks_s[i] = _clamp(0.6 * g, BREAK_MIN_S, BREAK_BEHIND_S if voice_behind else BREAK_MAX_S)
    glossary = glossary or []
    taken: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(sentences))}
    same_n = len(features) == len(sentences)
    for k, f in enumerate(features):
        if f is None:
            continue
        for s in f.stressed:
            kind = _en_pattern(s["word"], glossary)
            if kind is None:
                plan.reasons.append(f"stress on «{s['word']}» not carried over: no sure English word")
                continue
            for i in [k] if same_n else list(range(len(sentences))):
                if len(taken[i]) >= MAX_STRESS_PER_SENTENCE:
                    continue
                span = _neg_span(sentences[i], taken[i]) if kind[0] == "negation" else _find(kind[1], sentences[i],
                                                                                            taken[i])  # fmt: skip
                if span:
                    taken[i].append(span)
                    plan.stress.append(Stress(i, span[0], span[1], sentences[i][span[0] : span[1]], s["word"]))
                    break
    if profile == "studio":
        plan.instruct = studio_instruction_en(plan)
    return plan


def studio_instruction_en(plan: SpeechPlan) -> str:
    pace = "at a calm, unhurried pace" if plan.rate < 0.99 else "at a lively pace" if plan.rate > 1.02 else ""
    energy = "with quiet warmth" if plan.gain_db < -0.5 else "with conviction" if plan.gain_db > 0.5 else ""
    parts = ["Speak English as a sincere church interpreter: natural, warm and clear, not theatrical", pace, energy]
    if plan.stress:
        parts.append("gently stress " + ", ".join(f'"{s.ru}"' for s in plan.stress))
    return ", ".join(p for p in parts if p) + "."
