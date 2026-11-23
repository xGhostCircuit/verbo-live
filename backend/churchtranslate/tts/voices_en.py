"""English voices for Russian → English (P12 step RE6). The Russian voice catalog (voices.py) is unchanged.

Owner decision (2026-11-13): test male AND female English voices; the owner picks by ear. Free voices are fine
even under non-commercial licenses; every license is shown. Measurements: BENCHMARKS.md RE6 (M5 Max): 12 real
Russian → English sermon translations per voice, `rtf` = synthesis time / audio length, `wer` = Whisper
round-trip word error rate (do they say the right words; naturalness needs a listener).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from churchtranslate.tts.engines import (
    MacSayEngine,
    MlxAudioEngine,
    PiperEngine,
    SpeechEngine,
    VoiceUnavailable,
    _join,
    voice_models_dir,
)
from churchtranslate.tts.voices import QWEN_17, QWEN_LIC, Voice

KOKORO = "mlx-community/Kokoro-82M-bf16"
KOKORO_LIC = "Apache-2.0 (Kokoro-82M); English text processing misaki Apache-2.0, spaCy MIT"
PIPER_EN_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/{loc}/{spk}/{q}/{name}.{ext}"
PIPER_EN_SHA256 = {  # pinned from the files downloaded and benchmarked on 2026-11-13
    ("en_US-lessac-high", "onnx"): "4cabf7c3a638017137f34a1516522032d4fe3f38228a843cc9b764ddcbcd9e09",
    ("en_US-lessac-high", "onnx.json"): "db42b97d9859f257bc1561b8ed980e7fb2398402050a74ddd6cbec931a92412f",
    ("en_US-amy-medium", "onnx"): "cf9ccdec59f05adee47173f6fb4d89e8b0c5f30c178748d2572fe4efd1d2724c",
    ("en_US-amy-medium", "onnx.json"): "8c9b8aa3ee122c6a63678bd68e586a067c6775116d32e13b7ec919520d8948bf",
    ("en_GB-alba-medium", "onnx"): "1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7",
    ("en_GB-alba-medium", "onnx.json"): "6214603a0dd60e9dcd05502e23ef07fbe3d9af36d3189c8cc3eb129e1a099d6f",
    ("en_US-ryan-high", "onnx"): "b3990d7606e183ec8dbfba70a4607074f162de1a0c412e0180d1ff60bb154eca",
    ("en_US-ryan-high", "onnx.json"): "c6d3b98f08315cb4bebf0d49d50fc4ff491b503c64b940cd3d5ca28543b48011",
    ("en_US-joe-medium", "onnx"): "abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2",
    ("en_US-joe-medium", "onnx.json"): "7b5f0293c0bf5bda8e377be1696da84af798befeef31038e43beefc01fe858da",
    ("en_GB-northern_english_male-medium", "onnx"): "57a219ae8e638873db7d18893304be5069c42868f392bb95c3ff17f0690d0689",
    ("en_GB-northern_english_male-medium", "onnx.json"):
        "69557ed3d974463453e9b0c09dd99a7ed0e52b8b87b64b357dbeeb2540a97d47",
}  # fmt: skip


KOKORO_ONNX_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{name}"
KOKORO_ONNX_SHA256 = {  # pinned from the files downloaded and tested on 2026-11-13
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


class KokoroOnnxEngine:
    """The same Kokoro-82M voices without Apple MLX (kokoro-onnx, MIT; ONNX Runtime on the processor): the Windows
    path for the owner's Kokoro voices (RE11). Pronunciation comes from espeak-ng instead of misaki, so a few words
    can sound slightly different from the Mac."""

    def __init__(self, voice_id: str, speaker: str) -> None:
        self.voice_id, self.speaker = voice_id, speaker
        self.lang = "en-gb" if speaker.startswith("b") else "en-us"
        self._k: object | None = None

    def files(self) -> list[tuple[str, Path, str]]:
        d = voice_models_dir() / "kokoro-onnx"
        return [(KOKORO_ONNX_URL.format(name=n), d / n, sha) for n, sha in KOKORO_ONNX_SHA256.items()]

    def load(self) -> None:
        try:
            from kokoro_onnx import Kokoro  # noqa: PLC0415
        except ImportError as exc:
            raise VoiceUnavailable("kokoro-onnx is not installed.") from exc
        from churchtranslate.tts.engines import verified_file  # noqa: PLC0415

        paths = [verified_file(url, dest, sha) for url, dest, sha in self.files()]
        self._k = Kokoro(str(paths[0]), str(paths[1]))

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        from churchtranslate.tts.engines import split_for_speech  # noqa: PLC0415

        assert self._k is not None
        chunks, sr = [], 24000
        for part in split_for_speech(text, 300):
            audio, sr = self._k.create(part, voice=self.speaker, speed=rate, lang=self.lang)  # type: ignore[attr-defined]
            chunks.append(np.asarray(audio, dtype=np.float32))
        return _join(chunks, sr), sr


class PiperEnglishEngine(PiperEngine):
    """Piper with an English voice file (same engine as the Russian Piper voices, CPU, every platform)."""

    def __init__(self, voice_id: str, name: str) -> None:
        super().__init__(voice_id, name)
        self.name = name  # e.g. "en_US-lessac-high"

    def load(self) -> None:
        try:
            import piper  # noqa: PLC0415
            from piper import PiperVoice  # noqa: PLC0415
        except ImportError as exc:
            raise VoiceUnavailable("Piper is not installed.") from exc
        import shutil  # noqa: PLC0415

        from churchtranslate.tts.engines import verified_file  # noqa: PLC0415

        d = voice_models_dir() / "piper"
        loc, spk, q = self.name.split("-")
        for ext in ("onnx", "onnx.json"):
            url = PIPER_EN_URL.format(loc=loc, spk=spk, q=q, name=self.name, ext=ext)
            verified_file(url, d / f"{self.name}.{ext}", PIPER_EN_SHA256[(self.name, ext)])
        espeak = d / "espeak-ng-data"
        if not (espeak / "phontab").exists():
            shutil.copytree(Path(str(piper.__file__)).parent / "espeak-ng-data", espeak, dirs_exist_ok=True)
        self._voice = PiperVoice.load(str(d / f"{self.name}.onnx"), espeak_data_dir=espeak)

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig  # noqa: PLC0415

        assert self._voice is not None
        chunks = list(self._voice.synthesize(text, syn_config=SynthesisConfig(length_scale=1.0 / rate)))  # type: ignore[attr-defined]
        sr = chunks[0].sample_rate if chunks else 22050
        return _join([c.audio_float_array for c in chunks], sr, 0.0), sr


def _kokoro(vid: str, label: str, g: str, accent: str) -> Voice:
    return Voice(
        f"kokoro-{vid}", f"{label} (Kokoro)", g, "mlx", KOKORO_LIC,
        f"Natural {accent} English voice; small and fast (Mac graphics chip; on Windows the processor).",
        "GPU" if sys.platform == "darwin" else "CPU", ("mac", "windows"), 330 if sys.platform == "darwin" else 354,
        {"repo": KOKORO, "model_type": "kokoro", "options": {"voice": vid, "lang_code": vid[0]}}, language="en",
    )  # fmt: skip


def _piper(name: str, label: str, g: str, lic: str) -> Voice:
    return Voice(
        f"piper-en-{name.split('-')[1]}", f"{label} (Piper)", g, "piper",
        f"Piper engine GPL-3.0; voice trained on {lic}",
        "Plain, very reliable English voice; runs on any computer with no graphics card. The backup voice.",
        "CPU", ("mac", "windows"), 75 if name.endswith("medium") else 115, {"file": name}, language="en",
    )  # fmt: skip


def _qwen(spk: str, g: str) -> Voice:
    return Voice(
        f"qwen-en-{spk.lower()}", f"{spk} (Qwen3-TTS)", g, "mlx", QWEN_LIC,
        "Expressive voice on the Mac graphics chip; larger and slower than Kokoro.",
        "GPU", ("mac",), 2300, {"repo": QWEN_17, "options": {"voice": spk.lower(), "lang_code": "english"}},
        language="en",
    )  # fmt: skip


def _mac(name: str, g: str, accent: str) -> Voice:
    return Voice(
        f"macos-en-{name.lower()}", f"{name} (macOS)", g, "macos", "Apple system voice (macOS only)",
        f"Built into the Mac ({accent}); needs no download. Robotic but always available.",
        "CPU", ("mac",), 0, {"voice": name}, rank=90, language="en",
    )  # fmt: skip


ENGLISH_VOICES: list[Voice] = [
    _kokoro("af_heart", "Heart", "female", "American"),
    _kokoro("af_bella", "Bella", "female", "American"),
    _kokoro("bf_emma", "Emma", "female", "British"),
    _kokoro("am_michael", "Michael", "male", "American"),
    _kokoro("am_fenrir", "Fenrir", "male", "American"),
    _kokoro("am_puck", "Puck", "male", "American"),
    _kokoro("bm_george", "George", "male", "British"),
    _piper("en_US-lessac-high", "Lessac", "female", "the Blizzard 2013 Lessac data (non-commercial research license)"),
    _piper("en_US-amy-medium", "Amy", "female", "Hi-Fi TTS reader 92 (CC BY 4.0) via Mycroft Mimic 3"),
    _piper("en_GB-alba-medium", "Alba", "female", "CC BY 4.0 data"),
    _piper("en_US-ryan-high", "Ryan", "male", "RyanSpeech (CC BY-NC-SA 4.0)"),
    _piper("en_US-joe-medium", "Joe", "male", "CC0 data"),
    _piper("en_GB-northern_english_male-medium", "Northern English", "male", "CC BY-SA 4.0 data"),
    _qwen("Ryan", "male"),
    _qwen("Aiden", "male"),
    _qwen("Serena", "female"),
    _qwen("Vivian", "female"),
    _mac("Samantha", "female", "American"),
    _mac("Karen", "female", "Australian"),
    _mac("Moira", "female", "Irish"),
    _mac("Daniel", "male", "British"),
]
MEASURED_EN: dict[str, dict] = {  # RE6 benchmark ("bad" = Whisper heard >10% different; 16 of 21 voices: only
    # «Baal», heard as "Bale"/"Ball" — a name, not a voice error)
    "kokoro-af_bella": {"rtf": 0.018, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "kokoro-af_heart": {"rtf": 0.019, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "kokoro-am_fenrir": {"rtf": 0.018, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "kokoro-am_michael": {"rtf": 0.018, "wer": 0.006, "bad_of_12": 0, "on": "M5 Max"},
    "kokoro-am_puck": {"rtf": 0.019, "wer": 0.015, "bad_of_12": 1, "on": "M5 Max"},
    "kokoro-bf_emma": {"rtf": 0.019, "wer": 0.012, "bad_of_12": 1, "on": "M5 Max"},
    "kokoro-bm_george": {"rtf": 0.018, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "macos-en-daniel": {"rtf": 0.083, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "macos-en-karen": {"rtf": 0.077, "wer": 0.0, "bad_of_12": 0, "on": "M5 Max"},
    "macos-en-moira": {"rtf": 0.089, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "macos-en-samantha": {"rtf": 0.107, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "piper-en-alba": {"rtf": 0.011, "wer": 0.003, "bad_of_12": 0, "on": "M5 Max"},
    "piper-en-amy": {"rtf": 0.011, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "piper-en-joe": {"rtf": 0.011, "wer": 0.02, "bad_of_12": 1, "on": "M5 Max"},
    "piper-en-lessac": {"rtf": 0.08, "wer": 0.017, "bad_of_12": 1, "on": "M5 Max"},
    "piper-en-northern_english_male": {"rtf": 0.012, "wer": 0.012, "bad_of_12": 1, "on": "M5 Max"},
    "piper-en-ryan": {"rtf": 0.081, "wer": 0.024, "bad_of_12": 1, "on": "M5 Max"},
    "qwen-en-aiden": {"rtf": 0.175, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "qwen-en-ryan": {"rtf": 0.174, "wer": 0.009, "bad_of_12": 1, "on": "M5 Max"},
    "qwen-en-serena": {"rtf": 0.174, "wer": 0.019, "bad_of_12": 1, "on": "M5 Max"},
    "qwen-en-vivian": {"rtf": 0.176, "wer": 0.004, "bad_of_12": 0, "on": "M5 Max"},
}
RANK_EN: dict[str, int] = {  # owner's listening order (2026-11-13): Michael (default), George, Heart; others options
    "kokoro-am_michael": 1, "kokoro-bm_george": 2, "kokoro-af_heart": 3, "kokoro-bf_emma": 4, "kokoro-af_bella": 5,
    "kokoro-am_fenrir": 6, "kokoro-am_puck": 7, "qwen-en-ryan": 10, "qwen-en-aiden": 11, "qwen-en-vivian": 12,
    "qwen-en-serena": 13, "piper-en-alba": 20, "piper-en-lessac": 21, "piper-en-ryan": 22, "piper-en-amy": 23,
    "piper-en-joe": 24, "piper-en-northern_english_male": 25,
}  # fmt: skip
ENGLISH_VOICES = [
    Voice(**{**v.__dict__, "measured": MEASURED_EN.get(v.id, {}), "rank": RANK_EN.get(v.id, v.rank)})
    for v in ENGLISH_VOICES
]
BY_ID_EN = {v.id: v for v in ENGLISH_VOICES}


def default_voice_en() -> Voice:
    return sorted((v for v in ENGLISH_VOICES if v.available_here()), key=lambda v: v.rank)[0]


def resolve_voice_en(voice_id: str) -> Voice:
    if voice_id == "auto":
        return default_voice_en()
    v = BY_ID_EN.get(voice_id)
    if v is None:
        raise KeyError(f"Unknown English voice {voice_id!r}.")
    return v


def build_engine_en(v: Voice) -> SpeechEngine:
    if v.params.get("model_type") == "kokoro" and sys.platform != "darwin":  # Windows: Kokoro through ONNX (RE11)
        return KokoroOnnxEngine(v.id, v.params["options"]["voice"])
    if v.engine == "piper":
        return PiperEnglishEngine(v.id, v.params["file"])
    if v.engine == "macos":
        return MacSayEngine(v.id, v.params["voice"])
    return MlxAudioEngine(v.id, v.params["repo"], dict(v.params["options"]), model_type=v.params.get("model_type"))


FALLBACK_EN = {"female": "piper-en-lessac", "male": "piper-en-ryan"}


def fallback_for_en(v: Voice) -> Voice | None:
    """Graphics-chip voices get a reliable Piper backup of the same gender for sentences they render badly."""
    return BY_ID_EN[FALLBACK_EN[v.gender]] if v.engine == "mlx" else None


# --------------------------------------------------------------------------- English text for speech

_RANGE = re.compile(r"\b(\d{1,3}):(\d{1,3})\s*[-–]\s*(\d{1,3})\b")
_VERSE = re.compile(r"\b(\d{1,3}):(\d{1,3})\b")
_CAPS = {"LORD": "Lord", "GOD": "God", "JEHOVAH": "Jehovah"}
# "2 Thessalonians" is said "Second Thessalonians", never "two Thessalonians" (owner, live 2026-11-18)
_NUMBERED_BOOK = re.compile(
    r"\b([1-3])(?:st|nd|rd)?\s+(Samuel|Kings|Chronicles|Corinthians|Thessalonians|Timothy|Peter|John)\b"
)
_ORDINAL_EN = {"1": "First", "2": "Second", "3": "Third"}


def normalize_en(text: str, dictionary: list[tuple[str, str]] | None = None) -> str:
    """What the English voice should say. Never adds or drops words of the translation: only how references,
    brackets and small-caps divine names are read ("Isaiah 53:5" -> "Isaiah 53, verse 5")."""
    t = _NUMBERED_BOOK.sub(
        lambda m: (
            m.group(0)  # "in verse 2 Peter says…" is a verse number, not a book
            if re.search(r"\b(verses?|chapters?|v\.)\s*$", text[: m.start()], re.IGNORECASE)
            else f"{_ORDINAL_EN[m.group(1)]} {m.group(2)}"
        ),
        text,
    )
    t = _RANGE.sub(r"\1, verses \2 to \3", t)
    t = _VERSE.sub(r"\1, verse \2", t)
    t = re.sub(r"\b(LORD|GOD|JEHOVAH)\b", lambda m: _CAPS[m.group(1)], t)
    t = re.sub(r"[\[\]]", "", t).replace("«", '"').replace("»", '"')
    for word, say in dictionary or []:
        t = re.sub(rf"\b{re.escape(word)}\b", say, t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()
