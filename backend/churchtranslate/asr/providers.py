"""Concrete local ASR providers.

- MlxWhisperProvider: Apple Silicon (Metal). Verified on M2 Max, mlx-whisper 0.4.3.
- FasterWhisperProvider: Windows/Linux NVIDIA CUDA (CTranslate2). Written against
  the faster-whisper API but NOT yet run on NVIDIA hardware; see STATUS.md.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from churchtranslate.asr.base import RecognizedWord

log = logging.getLogger(__name__)


def resolve_model_files(repo_or_path: str) -> tuple[str, bool]:
    """Return (local directory, downloaded_now).

    Uses the local cache first with no network access, so a church computer
    with the model installed never contacts huggingface.co (verified: passing
    the repo id made mlx-whisper check the hub on every load).

    A missing model is NOT downloaded silently (step 14, H4: downloads are explicit, sized and confirmed in the
    Models page or setup wizard). Developer benchmark commands set CT_ALLOW_AUTO_DOWNLOAD=1.
    """
    import os  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if Path(repo_or_path).is_dir():
        return repo_or_path, False
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: PLC0415

    try:
        return snapshot_download(repo_or_path, local_files_only=True), False
    except LocalEntryNotFoundError:
        if os.environ.get("CT_ALLOW_AUTO_DOWNLOAD") != "1":
            from churchtranslate.models.manager import ModelNotDownloadedError  # noqa: PLC0415

            raise ModelNotDownloadedError(
                f"The AI model “{repo_or_path}” is not on this computer yet. Open Models to download it."
            ) from None
        log.info("Model %s not cached; downloading (CT_ALLOW_AUTO_DOWNLOAD)", repo_or_path)
        return snapshot_download(repo_or_path), True


class MlxWhisperProvider:
    name = "mlx_whisper"

    def __init__(self, model: str = "mlx-community/whisper-large-v3-turbo", language: str = "en") -> None:
        self.model = model
        self.language = language
        self.local_path: str | None = None
        self.downloaded_now = False

    def load(self) -> None:
        import mlx_whisper  # noqa: PLC0415

        self._mlx_whisper = mlx_whisper
        # MLX keeps freed graphics buffers for reuse; every pass has a new window length, so that cache grew without
        # end (1.3 → 5.2 GB in 160 passes; the app +1 GB in a 35-min sermon). 256 MB is as fast (measured 2026-11-13).
        import mlx.core as mx  # noqa: PLC0415

        mx.set_cache_limit(256 * 1024 * 1024)
        self.local_path, self.downloaded_now = resolve_model_files(self.model)
        # Warm-up loads the weights so the first live pass is not slow.
        self._mlx_whisper.transcribe(np.zeros(16_000, dtype=np.float32), path_or_hf_repo=self.local_path,
                                  language=self.language)  # fmt: skip

    def transcribe(self, audio: np.ndarray, prompt: str | None) -> list[RecognizedWord]:
        result: dict[str, Any] = self._mlx_whisper.transcribe(  # type: ignore[assignment]
            audio,
            path_or_hf_repo=self.local_path or self.model,
            language=self.language,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            temperature=(0.0, 0.2, 0.4),
            hallucination_silence_threshold=2.0,
        )
        words: list[RecognizedWord] = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                text = w["word"].strip()
                if text:
                    words.append(RecognizedWord(text, float(w["start"]), float(w["end"]), w.get("probability")))
        return words


def prepare_cuda_dlls() -> list[str]:
    """Windows: make the NVIDIA cuBLAS/cuDNN DLLs from the `nvidia-*-cu12` wheels findable. Returns the folders."""
    if sys.platform != "win32":
        return []
    import importlib.util  # noqa: PLC0415

    dirs: list[str] = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        with contextlib.suppress(ImportError, ValueError):
            spec = importlib.util.find_spec(pkg)
            for root in spec.submodule_search_locations or [] if spec else []:
                b = Path(root) / "bin"
                if b.is_dir() and str(b) not in dirs:
                    dirs.append(str(b))
    for d in dirs:
        with contextlib.suppress(OSError):
            os.add_dll_directory(d)  # type: ignore[attr-defined]
    if dirs:
        os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])
    return dirs


_GPU_PROBE = """
import sys, numpy as np
from churchtranslate.asr.providers import prepare_cuda_dlls
prepare_cuda_dlls()
from faster_whisper import WhisperModel
m = WhisperModel(sys.argv[1], device="cuda", compute_type="float16", local_files_only=True)
segs, _ = m.transcribe(np.zeros(16000, dtype=np.float32), language="en")
list(segs)
print("cuda-ok")
"""


def cuda_works(model: str, timeout_s: float = 180.0) -> tuple[bool, str]:
    """Load + run the model on the GPU in a SEPARATE process: a missing cuDNN DLL aborts the process outright,
    which must not take the app down. (ok, reason)."""
    try:
        import ctranslate2  # noqa: PLC0415

        if ctranslate2.get_cuda_device_count() == 0:
            return False, "no CUDA device visible to CTranslate2"
    except Exception as exc:  # noqa: BLE001
        return False, f"CTranslate2 not usable: {exc}"
    try:
        r = subprocess.run([sys.executable, "-c", _GPU_PROBE, model], capture_output=True, text=True,
                           timeout=timeout_s, check=False)  # fmt: skip
    except subprocess.TimeoutExpired:
        return False, "GPU check timed out"
    if "cuda-ok" in r.stdout:
        return True, "GPU check passed"
    tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [f"exit code {r.returncode}"]
    return False, f"GPU check failed: {tail[0][:200]}"


class FasterWhisperProvider:
    """faster-whisper (CTranslate2): NVIDIA GPU (float16) on Windows, else CPU (int8). Model = HF repo id, loaded
    from the local cache only (downloads are explicit, Models page)."""

    name = "faster_whisper"

    def __init__(self, model: str = "mobiuslabsgmbh/faster-whisper-large-v3-turbo", device: str = "auto",
                 compute_type: str = "auto", language: str = "en") -> None:  # fmt: skip
        self.model = model
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.note = ""  # why this device was chosen (shown in status / doctor report)
        self.beam_size = 5
        self.device_used, self.compute_used = "", ""

    def load(self) -> None:
        prepare_cuda_dlls()
        from faster_whisper import WhisperModel  # noqa: PLC0415 - Windows dependency

        from churchtranslate.models.manager import ModelNotDownloadedError, local_snapshot  # noqa: PLC0415

        if "/" in self.model and not Path(self.model).exists():
            snap = local_snapshot(self.model, "model.bin")
            if snap is None:
                raise ModelNotDownloadedError(f"{self.model} is not downloaded yet (Models page).")
            self.model = str(snap)
        device = self.device
        if device == "auto":
            ok, why = cuda_works(self.model)
            device, self.note = ("cuda", why) if ok else ("cpu", why)
        # GPU: float16. int8_float16 would save 1 GB but dropped a 24-word Russian passage on a real sermon, every
        # run (English was 99.2 % identical); RTX 3070, 2026-12-07. Rule 1: never omit speech.
        compute = self.compute_type if self.compute_type != "auto" else "float16" if device == "cuda" else "int8"
        threads = psutil.cpu_count(logical=False) or 4
        try:
            self._model = WhisperModel(self.model, device=device, compute_type=compute, cpu_threads=threads,
                                       local_files_only=True)  # fmt: skip
        except Exception as exc:
            if device != "cuda" or self.device != "auto":
                raise
            self.note = f"GPU load failed ({exc}); using the CPU"
            device, compute = "cpu", "int8"
            self._model = WhisperModel(self.model, device=device, compute_type=compute, cpu_threads=threads,
                                       local_files_only=True)  # fmt: skip
        self.device_used, self.compute_used = device, compute
        self.beam_size = 5 if device == "cuda" else 1  # CPU: greedy decoding, ~2x faster (BENCHMARKS step 16)

    def transcribe(self, audio: np.ndarray, prompt: str | None) -> list[RecognizedWord]:
        segments, _info = self._model.transcribe(
            audio,
            language=self.language,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            beam_size=self.beam_size,
        )
        words: list[RecognizedWord] = []
        for seg in segments:
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append(RecognizedWord(text, float(w.start), float(w.end), w.probability))
        return words


def english_only(model: str) -> bool:
    """Whisper `.en` checkpoints (e.g. faster-whisper-small.en) only understand English."""
    return model.rstrip("/").lower().endswith(".en") or ".en-" in model.lower()


def build_provider(provider: str, model: str, language: str = "en") -> MlxWhisperProvider | FasterWhisperProvider:
    if language != "en" and english_only(model):
        raise ValueError(f"“{model}” understands English only; choose a multilingual Whisper model for {language}.")
    if provider == "mlx_whisper":
        return MlxWhisperProvider(model, language=language)
    if provider == "faster_whisper":
        return FasterWhisperProvider(model, language=language)
    raise ValueError(f"Unknown ASR provider {provider!r}")
