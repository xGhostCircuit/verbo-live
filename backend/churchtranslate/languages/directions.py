"""Interpretation directions (P12 §6): which way the app interprets, and what is really built for each.

Honest by construction: every part has `built` set only when its code AND its real-audio test exist (rule 6). The
session start reads this list, so a part that is not built is never run (Russian text is never sent to the
English → Russian translator). Update a part here in the same commit that finishes its RE step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

DirectionId = Literal["en-ru", "ru-en"]


@dataclass(frozen=True)
class Part:
    id: str  # speech_recognition | translation | verification | bible | glossary | voice | phones
    label: str
    built: bool
    note: str = ""


@dataclass(frozen=True)
class Direction:
    id: DirectionId
    source: Literal["en", "ru"]
    target: Literal["ru", "en"]
    title: str  # "English → Russian"
    summary: str
    status: Literal["ready", "in_development"]
    parts: tuple[Part, ...]

    def built(self, part: str) -> bool:
        return any(p.id == part and p.built for p in self.parts)


DIRECTIONS: dict[str, Direction] = {
    "en-ru": Direction(
        "en-ru", "en", "ru", "English → Russian",
        "The speaker speaks English; listeners hear and read Russian.",
        "ready",
        (
            Part("speech_recognition", "English speech recognition", True, "Whisper on this computer"),
            Part("translation", "Russian translation", True, "Local AI model, sermon context and glossary"),
            Part("verification", "Translation checking", True, "Checks + meaning reviewer, attention list"),
            Part("bible", "Bible quotations", True, "Russian Synodal text, English → Synodal numbering"),
            Part("glossary", "Church glossary", True, "English → Russian terms with history"),
            Part("voice", "Russian voice", True, "Silero Ксения and other Russian voices"),
            Part("phones", "Phones and internet", True, "Russian listener page, Wi-Fi and Cloudflare"),
        ),
    ),
    "ru-en": Direction(
        "ru-en", "ru", "en", "Russian → English",
        "The speaker speaks Russian; listeners hear and read English.",
        "ready",  # all 7 parts built and tested (RE1–RE11, 2026-11-13)
        (
            Part("speech_recognition", "Russian speech recognition", True,
                 "Whisper on this computer, Russian vocabulary and sentence rules (step RE1)"),
            Part("translation", "English translation", True,
                 "Local AI model, sermon context; Russian → English rules (step RE2)"),
            Part("verification", "Translation checking", True,
                 "Checks + meaning reviewer, He/Him rule, unclear-recognition notes (step RE3)"),
            Part("bible", "Bible quotations", True,
                 "Russian references, Synodal → English numbering, ESV (imported) or KJV text (step RE4)"),
            Part("glossary", "Church glossary", True,
                 "Russian → English terms (own versioned list), Russian word forms, alternatives (step RE5)"),
            Part("voice", "English voice", True, "Kokoro, Piper and other English voices, male and female (step RE6)"),
            Part("phones", "Phones and internet", True,
                 "English phone page on the church Wi‑Fi and over the internet; optional Russian line (step RE7)"),
        ),
    ),
}  # fmt: skip


def get(direction: str) -> Direction:
    return DIRECTIONS[direction]


def describe(current: str) -> dict[str, Any]:
    out = [asdict(d) | {"built_parts": sum(p.built for p in d.parts), "total_parts": len(d.parts)}
           for d in DIRECTIONS.values()]  # fmt: skip
    return {"current": current, "directions": out}
