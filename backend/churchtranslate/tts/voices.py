"""Catalog of Russian voices the operator can choose, with honest license and measured numbers.

Owner decision (2026-11-11): free voices are acceptable even under non-commercial licenses;
every license is still shown. Measurements: docs/architecture/BENCHMARKS.md (M5 Max, 2026-11-11).
`rtf` = synthesis time / audio length (lower is faster; < 1 is faster than real time).
`cer` = Whisper round-trip character error rate on 23 sermon sentences (lower = clearer).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Literal

from churchtranslate.models.location import PROJECT_ROOT
from churchtranslate.tts.engines import (
    MacSayEngine,
    MlxAudioEngine,
    MmsEngine,
    PiperEngine,
    SileroEngine,
    SpeechEngine,
)

Engine = Literal["piper", "silero", "macos", "mlx", "mms"]

QWEN_17 = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
QWEN_06 = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
QWEN_BASE = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
VOXCPM2 = "mlx-community/VoxCPM2-8bit"
# Designed voices are locked to one synthetic sample of themselves (made by the model, not a real person), so the
# voice stays the same between sentences (design mode alone varied 23-48% in pitch; locked: 4-9%).
VOICE_REFS = PROJECT_ROOT / "data" / "voices"


def _ref(name: str) -> str:
    return str(VOICE_REFS / f"{name}.wav")


def _ref_text(name: str) -> str:
    return json.loads((VOICE_REFS / "references.json").read_text("utf-8"))[name]


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    gender: str  # "male" or "female"
    engine: Engine
    license: str
    summary: str
    device: Literal["CPU", "GPU"]
    platforms: tuple[str, ...]  # "mac", "windows"
    download_mb: int
    params: dict = field(default_factory=dict)
    measured: dict = field(default_factory=dict)  # filled from the benchmark
    rank: int = 50  # 1 = recommended first
    accent_note: str | None = None
    language: str = "ru"  # language the voice speaks; English voices (Russian → English, RE6) are in voices_en.py

    def available_here(self) -> bool:
        mac = sys.platform == "darwin"
        return ("mac" if mac else "windows") in self.platforms

    def public(self) -> dict:
        d = asdict(self)
        d["available"] = self.available_here()
        return d


PIPER_LIC = "Piper engine GPL-3.0; voice trained on {data}"
SILERO_LIC = "CC BY-NC-SA 4.0 (free, non-commercial)"
QWEN_LIC = "Apache-2.0"

VOICES: list[Voice] = [
    *[
        Voice(
            f"silero-{spk}",
            f"{label} (Silero)",
            g,
            "silero",
            SILERO_LIC,
            "Natural Russian voice made for Russian; very fast on any computer.",
            "CPU",
            ("mac", "windows"),
            140,
            {"speaker": spk},
        )
        for spk, label, g in [
            ("aidar", "Айдар", "male"),
            ("eugene", "Евгений", "male"),
            ("baya", "Бая", "female"),
            ("kseniya", "Ксения (вариант 2)", "female"),
            ("xenia", "Ксения", "female"),
        ]
    ],
    *[
        Voice(
            f"piper-{spk}",
            f"{label} (Piper)",
            g,
            "piper",
            PIPER_LIC.format(data=data),
            "Basic, very reliable voice; runs on any computer with no graphics card. The fallback voice.",
            "CPU",
            ("mac", "windows"),
            63,
            {"speaker": spk},
        )
        for spk, label, g, data in [
            ("dmitri", "Дмитрий", "male", "CC0 data"),
            ("denis", "Денис", "male", "CC0 data"),
            ("irina", "Ирина", "female", "RHVoice data (license not stated)"),
            ("ruslan", "Руслан", "male", "RUSLAN corpus, CC BY-NC-SA 4.0"),
        ]
    ],
    *[
        Voice(
            f"qwen-{spk.lower()}",
            f"{spk.replace('_', ' ')} (Qwen3-TTS)",
            g,
            "mlx",
            QWEN_LIC,
            "Expressive multilingual voice on the Mac graphics chip. Built-in voices are not native Russian speakers.",
            "GPU",
            ("mac",),
            2300,
            {"repo": QWEN_17, "options": {"voice": spk.lower(), "lang_code": "russian"}},
            accent_note="May have a slight foreign accent; listen before choosing.",
        )
        for spk, g in [
            ("Ryan", "male"),
            ("Aiden", "male"),
            ("Eric", "male"),
            ("Dylan", "male"),
            ("Uncle_Fu", "male"),
            ("Serena", "female"),
            ("Vivian", "female"),
            ("Ono_Anna", "female"),
            ("Sohee", "female"),
        ]
    ],
    *[
        Voice(
            f"qwen06-{spk.lower()}",
            f"{spk} (Qwen3-TTS small)",
            g,
            "mlx",
            QWEN_LIC,
            "Smaller, lighter Qwen3-TTS model for Macs with less memory.",
            "GPU",
            ("mac",),
            1000,
            {"repo": QWEN_06, "options": {"voice": spk.lower(), "lang_code": "russian"}},
            accent_note="May have a slight foreign accent; listen before choosing.",
        )
        for spk, g in [("Ryan", "male"), ("Serena", "female")]
    ],
    Voice(
        "voxcpm2-male",
        "Мужской голос (VoxCPM2)",
        "male",
        "mlx",
        "Apache-2.0",
        "Warm designed Russian voice on the Mac graphics chip, locked to one sample so it stays the same.",
        "GPU",
        ("mac",),
        2200,
        {"repo": VOXCPM2, "options": {"ref_audio": _ref("voxcpm2-male")}},
    ),
    Voice(
        "voxcpm2-female",
        "Женский голос (VoxCPM2)",
        "female",
        "mlx",
        "Apache-2.0",
        "Designed Russian voice on the Mac graphics chip, locked to one sample so it stays the same.",
        "GPU",
        ("mac",),
        2200,
        {"repo": VOXCPM2, "options": {"ref_audio": _ref("voxcpm2-female")}},
    ),
    *[
        Voice(
            f"qwen-design-{g}",
            f"{label} (Qwen3-TTS designed)",
            g,
            "mlx",
            QWEN_LIC,
            "Voice designed from a description of a calm church interpreter, locked to one sample.",
            "GPU",
            ("mac",),
            2300,
            {
                "repo": QWEN_BASE,
                "options": {
                    "ref_audio": _ref(f"qwen-design-{g}"),
                    "ref_text_key": f"qwen-design-{g}",
                    "lang_code": "russian",
                },
            },
        )
        for g, label in [("male", "Мужской голос"), ("female", "Женский голос")]
    ],
    Voice(
        "mms-rus",
        "MMS (Meta)",
        "male",
        "mms",
        "CC BY-NC 4.0 (free, non-commercial)",
        "Research voice from Meta; plain and clear. Ignores the speed setting.",
        "CPU",
        ("mac",),
        150,
        {"repo": "facebook/mms-tts-rus"},
    ),
    Voice(
        "macos-milena",
        "Милена (macOS)",
        "female",
        "macos",
        "Apple system voice (macOS only)",
        "Built into the Mac; needs no download. Robotic but always available.",
        "CPU",
        ("mac",),
        0,
        {"voice": "Milena"},
        rank=90,
    ),
]
MEASURED = {
    "macos-milena": {"rtf": 0.102, "cer": 0.021, "bad_of_23": 1, "on": "M5 Max"},
    "piper-denis": {"rtf": 0.013, "cer": 0.024, "bad_of_23": 1, "on": "M5 Max"},
    "piper-dmitri": {"rtf": 0.013, "cer": 0.073, "bad_of_23": 4, "on": "M5 Max"},
    "piper-irina": {"rtf": 0.012, "cer": 0.03, "bad_of_23": 2, "on": "M5 Max"},
    "piper-ruslan": {"rtf": 0.013, "cer": 0.03, "bad_of_23": 0, "on": "M5 Max"},
    "qwen-aiden": {"rtf": 0.18, "cer": 0.027, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-dylan": {"rtf": 0.179, "cer": 0.024, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-eric": {"rtf": 0.179, "cer": 0.072, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-ono_anna": {"rtf": 0.184, "cer": 0.021, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-ryan": {"rtf": 0.182, "cer": 0.023, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-serena": {"rtf": 0.184, "cer": 0.035, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-sohee": {"rtf": 0.184, "cer": 0.016, "bad_of_23": 1, "on": "M5 Max"},
    "qwen-uncle_fu": {"rtf": 0.184, "cer": 0.023, "bad_of_23": 2, "on": "M5 Max"},
    "qwen-vivian": {"rtf": 0.186, "cer": 0.035, "bad_of_23": 2, "on": "M5 Max"},
    "silero-aidar": {"rtf": 0.006, "cer": 0.004, "bad_of_23": 0, "on": "M5 Max"},
    "silero-baya": {"rtf": 0.006, "cer": 0.004, "bad_of_23": 0, "on": "M5 Max"},
    "silero-eugene": {"rtf": 0.006, "cer": 0.007, "bad_of_23": 0, "on": "M5 Max"},
    "silero-kseniya": {"rtf": 0.006, "cer": 0.012, "bad_of_23": 1, "on": "M5 Max"},
    "silero-xenia": {"rtf": 0.006, "cer": 0.003, "bad_of_23": 0, "on": "M5 Max"},
    "voxcpm2-male": {"rtf": 0.225, "cer": 0.004, "bad_of_23": 0, "on": "M5 Max"},
    "voxcpm2-female": {"rtf": 0.214, "cer": 0.008, "bad_of_23": 0, "on": "M5 Max"},
    "qwen-design-male": {"rtf": 0.2, "cer": 0.003, "bad_of_23": 0, "on": "M5 Max"},
    "qwen-design-female": {"rtf": 0.207, "cer": 0.004, "bad_of_23": 0, "on": "M5 Max"},
    "qwen06-ryan": {"rtf": 0.156, "cer": 0.013, "bad_of_23": 0, "on": "M5 Max"},
    "qwen06-serena": {"rtf": 0.155, "cer": 0.014, "bad_of_23": 1, "on": "M5 Max"},
    "mms-rus": {"rtf": 0.077, "cer": 0.064, "bad_of_23": 1, "on": "M5 Max"},
}
RANK = {  # owner's listening order (2026-11-11) first; the top one is the default
    "silero-xenia": 1,
    "silero-aidar": 2,
    "silero-baya": 3,
    "silero-eugene": 4,
    "voxcpm2-male": 5,
    "silero-kseniya": 6,
    "qwen-design-male": 7,
    "qwen-design-female": 8,
    "voxcpm2-female": 9,
    "piper-ruslan": 10,
    "piper-denis": 11,
    "piper-irina": 12,
    "piper-dmitri": 13,
    **{
        f"qwen-{s}": 20 + i
        for i, s in enumerate(["sohee", "ryan", "uncle_fu", "dylan", "aiden", "ono_anna", "serena", "vivian", "eric"])
    },
    "qwen06-ryan": 30,
    "qwen06-serena": 31,
    "mms-rus": 40,
}
VOICES = [Voice(**{**v.__dict__, "measured": MEASURED.get(v.id, {}), "rank": RANK.get(v.id, v.rank)}) for v in VOICES]
BY_ID = {v.id: v for v in VOICES}


def default_voice() -> Voice:
    ranked = sorted((v for v in VOICES if v.available_here()), key=lambda v: v.rank)
    return ranked[0]


def resolve_voice(voice_id: str) -> Voice:
    if voice_id == "auto":
        return default_voice()
    v = BY_ID.get(voice_id)
    if v is None:
        raise KeyError(f"Unknown voice {voice_id!r}.")
    return v


def build_engine(v: Voice) -> SpeechEngine:
    if v.engine == "piper":
        return PiperEngine(v.id, v.params["speaker"])
    if v.engine == "silero":
        return SileroEngine(v.id, v.params["speaker"])
    if v.engine == "macos":
        return MacSayEngine(v.id, v.params["voice"])
    if v.engine == "mms":
        return MmsEngine(v.id, v.params["repo"])
    opts = dict(v.params["options"])
    if "ref_text_key" in opts:
        opts["ref_text"] = _ref_text(opts.pop("ref_text_key"))
    return MlxAudioEngine(v.id, v.params["repo"], opts)


FALLBACK_VOICE = "silero-xenia"


def fallback_for(v: Voice) -> Voice | None:
    """Generative GPU voices get a reliable backup voice for sentences they render badly."""
    return BY_ID[FALLBACK_VOICE] if v.engine == "mlx" else None
