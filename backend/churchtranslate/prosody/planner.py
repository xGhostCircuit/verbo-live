"""Expressive speech planner (step 13, E7/E8): how the Russian voice should say an approved translation.

Meaning-aware, never a copy of the English melody (Russian intonation is different), never theatrical:
- pace follows the speaker's pace a little (at most -5 % / +6 %) — never slower while the voice is behind;
- pauses between sentences follow the speaker's real pauses (only where he actually paused, 0.12-0.6 s), and shrink
  while the voice is behind (Russian is already ~90 % of the sermon's length, BENCHMARKS step 12);
- a Russian word is stressed only when the speaker stressed the English word AND its Russian counterpart is known
  from meaning (negation → «не …», only → «только», never → «никогда», glossary terms → their Russian form). There is
  no word alignment guess: an English stress without a sure Russian match is dropped (and the reason is recorded);
- loudness follows the speaker's loudness slightly (±1.5 dB).
The words are exactly the approved text: the plan changes how they are said, never what is said (E3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from churchtranslate.prosody.analyze import Features, clean_word

Profile = Literal["natural", "expressive", "studio"]
RATE_MIN, RATE_MAX = 0.95, 1.06
GAIN_MAX_DB = 1.5
BREAK_MIN_S, BREAK_MAX_S, BREAK_BEHIND_S = 0.12, 0.6, 0.15
PASTOR_PAUSE_S = 0.35  # below this the speaker did not really pause between the sentences
MAX_STRESS_PER_SENTENCE = 1

_NEG_EN = {"not", "no", "never", "nothing", "nobody", "none", "nor", "neither", "cannot"}
_NEG_RU = re.compile(r"\b(не|ни|нет|никогда|ничего|ничто|никто|никого|нельзя)\b", re.I)
# English word -> Russian word pattern (meaning, not position)
_LEX: dict[str, str] = {
    "only": r"только", "all": r"вс[её]|всех|всем|всеми|весь|вся", "every": r"кажд\w*|вс[её]\w*",
    "everyone": r"вс[её]\w*|кажд\w*", "everything": r"вс[её]", "always": r"всегда", "never": r"никогда",
    "nothing": r"ничего|ничто", "impossible": r"невозможно", "forever": r"навсегда|вечн\w*",
    "everlasting": r"вечн\w*", "eternal": r"вечн\w*", "must": r"должн\w*", "yes": r"да", "today": r"сегодня",
    "now": r"сейчас|теперь", "free": r"даром|бесплатн\w*|свобод\w*", "perfect": r"совершен\w*",
}  # fmt: skip
_SENT = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Stress:
    sentence: int
    start: int  # character span in that Russian sentence
    end: int
    ru: str
    en: str


@dataclass
class SpeechPlan:
    profile: Profile
    sentences: list[str]
    rate: float = 1.0
    gain_db: float = 0.0
    breaks_s: list[float] = field(default_factory=list)  # after sentence i (len = len(sentences) - 1); 0 = default
    stress: list[Stress] = field(default_factory=list)
    instruct: str | None = None  # studio voices: a style instruction
    reasons: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def pause_s(self) -> float:
        return sum(self.breaks_s)

    def summary(self) -> dict[str, Any]:
        return {"profile": self.profile, "rate": round(self.rate, 3), "gain_db": round(self.gain_db, 1),
                "breaks_s": [round(b, 2) for b in self.breaks_s], "stress": [s.ru for s in self.stress],
                "stress_from": [s.en for s in self.stress], "instruct": self.instruct,
                "reasons": self.reasons}  # fmt: skip


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT.split(text.strip()) if s]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _find(pattern: str, sentence: str, taken: list[tuple[int, int]]) -> tuple[int, int] | None:
    for m in re.finditer(rf"(?<!\w)({pattern})(?!\w)", sentence, re.I):
        if not any(a < m.end() and m.start() < b for a, b in taken):
            return m.start(), m.end()
    return None


def _neg_span(sentence: str, taken: list[tuple[int, int]]) -> tuple[int, int] | None:
    for m in _NEG_RU.finditer(sentence):
        a, b = m.start(), m.end()
        if m.group(1).lower() in ("не", "ни"):  # a clitic is stressed together with the word it negates
            nxt = re.match(r"\s+[\w-]+", sentence[b:])
            if nxt:
                b += nxt.end()
        if not any(x < b and a < y for x, y in taken):
            return a, b
    return None


def _ru_pattern(en_word: str, glossary: list[Any]) -> tuple[str, str] | None:
    """(kind, Russian pattern) for an English word whose Russian counterpart is known from meaning."""
    w = clean_word(en_word)
    if w in _NEG_EN or w.endswith("n't"):
        return ("negation", "")
    if w in _LEX:
        return ("word", _LEX[w])
    for g in glossary:
        # one-word Russian terms only: in "John" -> «Евангелие от Иоанна» the stressed word is not the first one
        ru = re.sub(r"[^\w-]", "", g.ru) if len(g.ru.split()) == 1 else ""
        if len(ru) >= 3 and g.pattern is not None and g.pattern.fullmatch(en_word.strip(" ,.;:!?\"'")):
            stem = ru[: max(3, len(ru) - 2)]
            return ("glossary", rf"{re.escape(stem)}\w*")
    return None


def plan_speech(profile: Profile, spoken_ru: str, features: list[Features | None], gaps_s: list[float],
                voice_behind: bool, glossary: list[Any] | None = None) -> SpeechPlan:  # fmt: skip
    """`features`: one per English source sentence (None = not analyzed); `gaps_s`: the speaker's pause after each
    source sentence but the last; `voice_behind`: the listener is already waiting (catch-up active or queue)."""
    sentences = split_sentences(spoken_ru) or [spoken_ru]
    plan = SpeechPlan(profile, sentences, breaks_s=[0.0] * (len(sentences) - 1))
    if profile == "natural":
        return plan
    feats = [f for f in features if f is not None and f.confidence >= 0.4]
    if not feats:
        plan.reasons.append("no measured delivery for this sentence: spoken plainly")
    # pace
    rel = [f.rate_rel for f in feats if f.rate_rel is not None]
    if rel:
        words = sum(f.words for f in feats if f.rate_rel is not None)
        r = sum(f.rate_rel * f.words for f in feats if f.rate_rel is not None) / max(words, 1)
        plan.rate = _clamp(1 + 0.4 * (r - 1), RATE_MIN, RATE_MAX)
        if voice_behind and plan.rate < 1.0:
            plan.rate = 1.0
            plan.reasons.append("speaker slowed down, but the voice is behind: normal pace kept")
    # loudness
    en = [f.energy_rel_db for f in feats if f.energy_rel_db is not None]
    if en:
        plan.gain_db = _clamp(0.3 * sum(en) / len(en), -GAIN_MAX_DB, GAIN_MAX_DB)
    # pauses between sentences: only where the speaker paused
    if len(sentences) > 1 and gaps_s:
        same = len(gaps_s) == len(sentences) - 1
        for i in range(len(sentences) - 1):
            g = gaps_s[i] if same else sorted(gaps_s)[len(gaps_s) // 2]
            if g >= PASTOR_PAUSE_S:
                plan.breaks_s[i] = _clamp(0.6 * g, BREAK_MIN_S, BREAK_BEHIND_S if voice_behind else BREAK_MAX_S)
    # stress: pastor's acoustically stressed words with a sure Russian counterpart
    glossary = glossary or []
    taken: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(sentences))}
    same_n = len(features) == len(sentences)
    for k, f in enumerate(features):
        if f is None:
            continue
        for s in f.stressed:
            kind = _ru_pattern(s["word"], glossary)
            if kind is None:
                plan.reasons.append(f"stress on “{s['word']}” not carried over: no sure Russian word")
                continue
            order = [k] if same_n else list(range(len(sentences)))
            for i in order:
                if len(taken[i]) >= MAX_STRESS_PER_SENTENCE:
                    continue
                span = _neg_span(sentences[i], taken[i]) if kind[0] == "negation" else _find(kind[1], sentences[i],
                                                                                            taken[i])  # fmt: skip
                if span:
                    taken[i].append(span)
                    plan.stress.append(Stress(i, span[0], span[1], sentences[i][span[0] : span[1]], s["word"]))
                    break
    if profile == "studio":
        plan.instruct = studio_instruction(plan, feats)
    return plan


def studio_instruction(plan: SpeechPlan, feats: list[Features]) -> str:
    pace = "at a calm, unhurried pace" if plan.rate < 0.99 else "at a lively pace" if plan.rate > 1.02 else ""
    energy = "with quiet warmth" if plan.gain_db < -0.5 else "with conviction" if plan.gain_db > 0.5 else ""
    parts = ["Speak Russian as a sincere church interpreter: natural, warm and clear, not theatrical", pace, energy]
    if plan.stress:
        parts.append("gently stress " + ", ".join(f"«{s.ru}»" for s in plan.stress))
    return ", ".join(p for p in parts if p) + "."
