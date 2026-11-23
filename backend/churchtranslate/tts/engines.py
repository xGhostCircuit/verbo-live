"""Russian voice engines. Every engine speaks exactly the text it is given (E3).

`load()` and `synthesize()` block; the speech service calls them only from its
dedicated voice thread (rule 7). Models live in the project `models/` folder when
it exists (external drive), otherwise in the app data folder.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

from churchtranslate.models.location import PROJECT_ROOT
from churchtranslate.paths import data_dir


class SpeechEngine(Protocol):
    voice_id: str

    def load(self) -> None: ...

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        """Mono float32 audio in [-1, 1] and its sample rate."""
        ...


class VoiceUnavailable(RuntimeError):
    pass


def voice_models_dir() -> Path:
    project = PROJECT_ROOT / "models"
    d = project if project.is_dir() else data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_file(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download if missing; return the file only if its SHA-256 matches the pinned value.

    Model files can run code when loaded (PyTorch pickles), so an unverified file is never loaded:
    a mismatching download is deleted before it is put in place; a mismatching existing file is refused.
    """
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        if not hmac.compare_digest(sha256(tmp), expected_sha256):
            tmp.unlink(missing_ok=True)
            raise VoiceUnavailable(f"Downloaded voice file {dest.name} failed its integrity check; not used.")
        tmp.replace(dest)
    elif not hmac.compare_digest(sha256(dest), expected_sha256):
        raise VoiceUnavailable(f"Voice file {dest} does not match its pinned checksum; delete it to download again.")
    return dest


def split_for_speech(text: str, max_chars: int = 220) -> list[str]:
    """Split long text at sentence, then clause boundaries; never drops or reorders words."""
    parts = [p for p in re.split(r"(?<=[.!?…])\s+", text.strip()) if p]
    out: list[str] = []
    for part in parts:
        rest = part
        while len(rest) > max_chars:
            cut = max(rest.rfind(sep, 0, max_chars) for sep in (", ", "; ", " — ", ": "))
            cut = cut if cut > max_chars // 3 else rest.rfind(" ", 0, max_chars)
            if cut <= 0:
                break
            out.append(rest[: cut + 1].strip())
            rest = rest[cut + 1 :].strip()
        out.append(rest)
    return out


def _join(chunks: list[np.ndarray], sr: int, gap_s: float = 0.12) -> np.ndarray:
    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for i, c in enumerate(chunks):
        if i:
            pieces.append(gap)
        pieces.append(np.asarray(c, dtype=np.float32).reshape(-1))
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------- Piper (CPU, every platform)

PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/{v}/medium/ru_RU-{v}-medium.{ext}"
PIPER_SHA256 = {  # pinned from the files downloaded and benchmarked on 2026-11-11
    ("denis", "onnx"): "879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841",
    ("denis", "onnx.json"): "e4fb4ab60262d1ab802c8c39301976c4135e545bc834a33c6eedc1f764df3bd6",
    ("dmitri", "onnx"): "f073356ebc4bd0f80c5af58df2953a5988bd5bdab1eb38635ce960b071fbefcb",
    ("dmitri", "onnx.json"): "667ef3117bc642c2892dff7690d8bdc8ca4228aeaa783b2dc1416df632855e0d",
    ("irina", "onnx"): "8ff38212d23da300bbe3705c645e6e5b9475f0bfde01558eb17813e22acaaaaa",
    ("irina", "onnx.json"): "c2ec28bb38e2b59e93b959b3e40348c1afebbd272f30fed5d41205d08e98a9d7",
    ("ruslan", "onnx"): "72a5f88e0b20928064eb45d88e1daa21f8af62d18613580d32cbb4aed48dcf7f",
    ("ruslan", "onnx.json"): "706a4fb17bc304abd07809b552deae615e64dcbffbfbd09854ba37ca59e88117",
}


class PiperEngine:
    def __init__(self, voice_id: str, speaker: str) -> None:
        self.voice_id, self.speaker = voice_id, speaker
        self._voice: object | None = None

    def _files(self) -> tuple[Path, Path]:
        d = voice_models_dir() / "piper"
        return d / f"ru_RU-{self.speaker}-medium.onnx", d / "espeak-ng-data"

    def load(self) -> None:
        try:
            import piper  # noqa: PLC0415
            from piper import PiperVoice  # noqa: PLC0415
        except ImportError as exc:
            raise VoiceUnavailable("Piper is not installed.") from exc
        onnx, espeak = self._files()
        for ext in ("onnx", "onnx.json"):
            f = onnx.parent / f"ru_RU-{self.speaker}-medium.{ext}"
            verified_file(PIPER_URL.format(v=self.speaker, ext=ext), f, PIPER_SHA256[(self.speaker, ext)])
        if not (espeak / "phontab").exists():  # espeak-ng has a short path buffer; keep its data near the models
            shutil.copytree(Path(str(piper.__file__)).parent / "espeak-ng-data", espeak, dirs_exist_ok=True)
        self._voice = PiperVoice.load(str(onnx), espeak_data_dir=espeak)

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig  # noqa: PLC0415

        assert self._voice is not None
        cfg = SynthesisConfig(length_scale=1.0 / rate)
        chunks = list(self._voice.synthesize(text, syn_config=cfg))  # type: ignore[attr-defined]
        sr = chunks[0].sample_rate if chunks else 22050
        return _join([c.audio_float_array for c in chunks], sr, 0.0), sr


# --------------------------------------------------------------------------- Silero v5 (CPU, PyTorch)

SILERO_URL = "https://models.silero.ai/models/tts/ru/v5_ru.pt"
SILERO_SHA256 = "7ba04d42340fe0398042eed2e0d12d62e23096d626b1b9feff4dcb1309197ab4"
_silero_lock = threading.Lock()
_silero_model: object | None = None


class SileroEngine:
    sample_rate = 48000
    ssml = True  # expressive speech: <prosody rate/pitch> per sentence (tts/expressive.py)

    def __init__(self, voice_id: str, speaker: str) -> None:
        self.voice_id, self.speaker = voice_id, speaker

    def load(self) -> None:
        global _silero_model  # noqa: PLW0603 - one shared model for all five speakers
        with _silero_lock:
            if _silero_model is not None:
                return
            try:
                import torch  # noqa: PLC0415
                from torch.package import package_importer  # noqa: PLC0415
            except ImportError as exc:
                raise VoiceUnavailable("PyTorch is not installed.") from exc
            path = verified_file(SILERO_URL, voice_models_dir() / "silero" / "v5_ru.pt", SILERO_SHA256)
            torch.set_num_threads(4)
            imp = package_importer.PackageImporter(str(path))
            _silero_model = imp.load_pickle("tts_models", "model")

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        assert _silero_model is not None
        chunks = []
        for part in split_for_speech(text, 800):
            if rate != 1.0:
                pct = f"{round(rate * 100)}%"
                audio = _silero_model.apply_tts(ssml_text=f'<speak><prosody rate="{pct}">{part}</prosody></speak>',  # type: ignore[attr-defined]
                                                speaker=self.speaker, sample_rate=self.sample_rate)  # fmt: skip
            else:
                audio = _silero_model.apply_tts(text=part, speaker=self.speaker,  # type: ignore[attr-defined]
                                                sample_rate=self.sample_rate)  # fmt: skip
            chunks.append(audio.numpy())
        return _join(chunks, self.sample_rate), self.sample_rate

    def synthesize_ssml(self, ssml: str) -> tuple[np.ndarray, int]:
        """One sentence as SSML built by tts/expressive.py (text already escaped)."""
        assert _silero_model is not None
        audio = _silero_model.apply_tts(ssml_text=ssml, speaker=self.speaker,  # type: ignore[attr-defined]
                                        sample_rate=self.sample_rate)  # fmt: skip
        return audio.numpy(), self.sample_rate


# --------------------------------------------------------------------------- Meta MMS (CPU, transformers)


class MmsEngine:
    """facebook/mms-tts-rus (VITS). Lowercase input; no speed control in the model, so `rate` is ignored."""

    def __init__(self, voice_id: str, repo: str = "facebook/mms-tts-rus") -> None:
        self.voice_id, self.repo = voice_id, repo
        self._model: object | None = None
        self._tok: object | None = None

    def load(self) -> None:
        try:
            from transformers import AutoTokenizer, VitsModel  # noqa: PLC0415
        except ImportError as exc:
            raise VoiceUnavailable("transformers/PyTorch are not installed.") from exc
        from churchtranslate.asr.providers import resolve_model_files  # noqa: PLC0415

        path, _ = resolve_model_files(self.repo)
        self._model = VitsModel.from_pretrained(path)
        self._tok = AutoTokenizer.from_pretrained(path)

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        import torch  # noqa: PLC0415

        assert self._model is not None and self._tok is not None
        sr = int(self._model.config.sampling_rate)  # type: ignore[attr-defined]
        chunks = []
        for part in split_for_speech(text, 300):
            with torch.no_grad():
                wav = self._model(**self._tok(part.lower(), return_tensors="pt")).waveform  # type: ignore[attr-defined,operator]
            chunks.append(wav[0].numpy())
        return _join(chunks, sr), sr


# --------------------------------------------------------------------------- macOS system voice (no download)


class MacSayEngine:
    def __init__(self, voice_id: str, system_voice: str = "Milena") -> None:
        self.voice_id, self.system_voice = voice_id, system_voice

    def load(self) -> None:
        if sys.platform != "darwin" or not shutil.which("say"):
            raise VoiceUnavailable("The macOS system voice is only available on a Mac.")
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
        if not re.search(rf"^{re.escape(self.system_voice)}\s", out, re.M):
            raise VoiceUnavailable(f"macOS voice {self.system_voice} is not installed (System Settings → Accessibility "
                                   "→ Spoken Content).")  # fmt: skip

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        import soundfile as sf  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as d:
            aiff, wav = f"{d}/a.aiff", f"{d}/a.wav"
            subprocess.run(["say", "-v", self.system_voice, "-r", str(round(175 * rate)), "-o", aiff, "--", text],
                           check=True)  # fmt: skip
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff, wav], check=True)
            audio, sr = sf.read(wav, dtype="float32")
        return np.asarray(audio, dtype=np.float32).reshape(-1), int(sr)


# --------------------------------------------------------------------------- MLX voices (Apple Silicon GPU)

BACKEND_DIR = Path(__file__).resolve().parents[2]


class MlxAudioEngine:
    """Qwen3-TTS (and other mlx-audio voices) in an isolated worker process."""

    def __init__(self, voice_id: str, repo: str, options: dict[str, object], timeout_s: float = 120.0,
                 model_type: str | None = None) -> None:  # fmt: skip
        self.model_type = model_type  # only when the model's config does not say (Kokoro, RE6)
        # Qwen3-TTS CustomVoice takes a style instruction per request (studio expressive speech)
        self.instruct = "CustomVoice" in repo
        self.voice_id, self.repo, self.options, self.timeout_s = voice_id, repo, options, timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        import json  # noqa: PLC0415

        if sys.platform != "darwin":
            raise VoiceUnavailable("This voice needs an Apple Silicon Mac.")
        if self._proc and self._proc.poll() is None:
            return
        from churchtranslate.asr.providers import resolve_model_files  # noqa: PLC0415

        path, _ = resolve_model_files(self.repo)
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "churchtranslate.tts.mlx_worker", "--model", path, "--options",
             json.dumps(self.options), *(["--model-type", self.model_type] if self.model_type else [])],
            cwd=str(BACKEND_DIR), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )  # fmt: skip
        ready = self._read()
        if not ready.get("ready"):
            raise VoiceUnavailable(f"Voice model failed to load: {ready}")

    def _read(self) -> dict:
        import json  # noqa: PLC0415

        assert self._proc and self._proc.stdout
        line = self._proc.stdout.readline()
        if not line:
            raise VoiceUnavailable("The voice worker stopped.")
        return json.loads(line)

    def synthesize(self, text: str, rate: float = 1.0, options: dict[str, object] | None = None
                   ) -> tuple[np.ndarray, int]:  # fmt: skip
        import base64  # noqa: PLC0415
        import json  # noqa: PLC0415

        with self._lock:
            if not self._proc or self._proc.poll() is not None:
                self.load()
            assert self._proc and self._proc.stdin
            chunks: list[np.ndarray] = []
            sr = 24000
            for part in split_for_speech(text, 300):
                req: dict[str, object] = {"text": part, "rate": rate}
                if options:
                    req["options"] = options
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()
                msg = self._read()
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                sr = int(msg["sample_rate"])
                pcm = np.frombuffer(base64.b64decode(msg["audio_b64"]), dtype="<i2")
                chunks.append(pcm.astype(np.float32) / 32767)
        return _join(chunks, sr), sr

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()


# --------------------------------------------------------------------------- test fixture


class ToneEngine:
    """TEST FIXTURE ONLY: a quiet tone whose length follows the text (0.06 s per character).
    Not a voice; never offered to operators and never reported as a real result (rule 4)."""

    sample_rate = 16000

    def __init__(self, voice_id: str = "test-tone", fail_on: str | None = None) -> None:
        self.voice_id, self.fail_on = voice_id, fail_on
        self.spoken: list[str] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("synthetic failure")
        self.spoken.append(text)
        n = int(len(text) * 0.06 / rate * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), self.sample_rate
