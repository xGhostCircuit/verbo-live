"""Language registry (step 14, LG1): which languages this build supports and what is installed for each.

Honest by construction: only languages with a working, tested pipeline are listed. Today that is English speech
in and Russian out. A new language is added here together with its pipeline (translation prompt + checks, voice,
Bible text, tests); there is no switch for a language that does not work.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from churchtranslate.bible.store import SOURCE as SYNODAL_SOURCE


@dataclass(frozen=True)
class Language:
    code: str  # BCP 47
    name: str  # English name
    native: str
    role: Literal["source", "target"]
    bible: str | None = None  # the Bible text used for quotations, if any
    bible_license: str | None = None
    notes: list[str] = field(default_factory=list)


LANGUAGES: tuple[Language, ...] = (
    Language(
        "en", "English", "English", "source", notes=["What the speaker speaks. Recognised by Whisper on this computer."]
    ),
    Language(
        "ru",
        "Russian",
        "Русский",
        "target",
        bible="Синодальный перевод",
        bible_license="Public domain",
        notes=[
            "Listeners get Russian text, and the Russian voice when it is turned on.",
            "Bible quotations use the Synodal text, with English → Synodal verse numbering.",
        ],
    ),
)


def describe(models: dict[str, Any], speech_enabled: bool) -> list[dict[str, Any]]:
    """Each language with what is installed for it now (from the model manager listing)."""
    items = models["items"]

    def installed(kind: str) -> list[str]:
        return [i["name"] for i in items if i["kind"] == kind and i["state"] in ("installed", "built_in")]

    out = []
    for lang in LANGUAGES:
        d: dict[str, Any] = asdict(lang)
        if lang.role == "source":
            asr = installed("asr")
            d |= {"enabled": True, "speech_recognition": asr, "ready": bool(asr)}
        else:
            tr, voices = installed("translation"), installed("voice")
            bible_ok = lang.bible is not None and SYNODAL_SOURCE.exists()
            d |= {"enabled": True, "translation": tr, "voices": voices, "bible_installed": bible_ok,
                  "listeners_get": "voice and text" if speech_enabled and voices else "text",
                  "ready": bool(tr)}  # fmt: skip
        out.append(d)
    return out
