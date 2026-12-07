"""`churchtranslate doctor` (step 16): check this computer and measure the AI, for the Windows test kit.

Writes one JSON report the owner can send back. Nothing leaves the computer. Every measurement says what it ran on;
the speech test uses the SYNTHETIC fixture voice (macOS `say`) unless a real recording is given with --audio.
Checks are independent: one failing (e.g. no NVIDIA driver) is reported and the rest still run.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_sermon_16k.wav"
PACKAGES = ["churchtranslate", "faster-whisper", "ctranslate2", "torch", "onnxruntime", "piper-tts", "sounddevice",
            "numpy", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "mlx", "mlx-whisper", "mlx-lm"]  # fmt: skip


def _check(report: dict[str, Any], name: str, fn: Callable[[], Any]) -> Any:
    t0 = time.perf_counter()
    try:
        out = fn()
        report[name] = {"ok": True, "s": round(time.perf_counter() - t0, 2), "result": out}
        return out
    except Exception as exc:  # noqa: BLE001 - every failure is a finding, not a crash
        report[name] = {"ok": False, "s": round(time.perf_counter() - t0, 2), "error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc(limit=4)[-1500:]}  # fmt: skip
        return None


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    with contextlib.suppress(Exception):
        import sounddevice as sd  # noqa: PLC0415

        out["portaudio"] = sd.get_portaudio_version()[1]
    return out


def nvidia() -> dict[str, Any]:
    from churchtranslate.asr.providers import prepare_cuda_dlls  # noqa: PLC0415
    from churchtranslate.hardware.detect import detect_nvidia, nvidia_smi  # noqa: PLC0415
    from churchtranslate.translation.llama_cpp import CUDA_12_4_MIN_DRIVER  # noqa: PLC0415

    gpus = [g.model_dump() for g in detect_nvidia()]
    out: dict[str, Any] = {"nvidia_smi": nvidia_smi(), "gpus": gpus, "cuda_dll_dirs": prepare_cuda_dlls()}
    for g in gpus:
        with contextlib.suppress(ValueError, TypeError):
            if float(g["driver"]) < CUDA_12_4_MIN_DRIVER:
                out["warning"] = f"Driver {g['driver']} is older than {CUDA_12_4_MIN_DRIVER}: update the NVIDIA driver."
    with contextlib.suppress(Exception):
        import ctranslate2  # noqa: PLC0415

        out["ctranslate2_cuda_devices"] = ctranslate2.get_cuda_device_count()
        if out["ctranslate2_cuda_devices"]:
            out["ctranslate2_cuda_compute_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
    return out


def audio() -> dict[str, Any]:
    import sounddevice as sd  # noqa: PLC0415

    from churchtranslate.audio.auto import best_device, kind  # noqa: PLC0415
    from churchtranslate.audio.devices import enumerate_input_devices  # noqa: PLC0415

    devs = enumerate_input_devices()
    best = best_device(devs, set())
    return {
        "host_apis": [h["name"] for h in sd.query_hostapis()],  # type: ignore[index]
        "inputs": [
            {
                "name": d.name,
                "host_api": d.host_api,
                "channels": d.max_input_channels,
                "kind": kind(d),
                "default": d.is_default_input,
                "rates": d.supported_sample_rates,
                "transport": d.transport,
                "manufacturer": d.manufacturer,
            }
            for d in devs
        ],
        "automatic_input_would_pick": f"{best.name} ({best.host_api})" if best else None,
    }


def models() -> list[dict[str, Any]]:
    from churchtranslate.models.manager import hf_scan, inventory, status  # noqa: PLC0415

    scan = hf_scan()
    return [{"id": it.id, "name": it.name, "size_gb": round(it.size_bytes / 1e9, 2)} | status(it, scan)
            for it in inventory()]  # fmt: skip


def clip(src: Path, start_s: float, seconds: float, dest: Path) -> Path:
    """A piece of a real recording for the speech test (16 kHz mono)."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    import soxr  # noqa: PLC0415

    info = sf.info(str(src))
    start = min(start_s, max(0.0, info.duration - seconds))
    x, sr = sf.read(str(src), start=int(start * info.samplerate), frames=int(seconds * info.samplerate),
                    dtype="float32", always_2d=True)  # fmt: skip
    mono = x.mean(axis=1).astype(np.float32)
    sf.write(str(dest), soxr.resample(mono, sr, 16000) if sr != 16000 else mono, 16000)
    return dest


def asr(audio_path: Path, provider: str, model: str, seconds: float | None = None) -> dict[str, Any]:
    import tempfile  # noqa: PLC0415

    from churchtranslate.cli import _transcribe  # noqa: PLC0415

    real = audio_path != FIXTURE
    with tempfile.TemporaryDirectory() as tmp:
        path = clip(audio_path, 600.0, seconds, Path(tmp) / "clip.wav") if real and seconds else audio_path
        r = asyncio.run(_transcribe(path, provider, model))
    text = " ".join(s["text"] for s in r.pop("segments"))
    return r | {"audio": audio_path.name, "synthetic": not real, "text_start": text[:300]}


def needed_items(hw: Any) -> list[Any]:
    """Downloads the recommended setup needs: speech model, translation model (+ llama.cpp engine), default voice.
    Windows (the installer runs this): the default voice of BOTH directions, so Russian → English works too."""
    from churchtranslate.models.catalog import by_task  # noqa: PLC0415
    from churchtranslate.models.manager import LLAMA_ENGINE, inventory  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415
    from churchtranslate.tts.voices import default_voice  # noqa: PLC0415

    rec = recommend(hw)
    # nothing fits: the app still runs the smallest translator (slowly, warned), so it must be here too
    tr = rec.translation or by_task("translation")[-1]
    want = {rec.asr.id, default_voice().id, LLAMA_ENGINE, tr.id}
    if sys.platform == "win32":
        from churchtranslate.tts.voices_en import default_voice_en  # noqa: PLC0415

        want.add(default_voice_en().id)
    return [it for it in inventory() if want & set(it.provides)]


def download(hw: Any) -> list[dict[str, Any]]:
    """Download what is missing (resumable, checked), printing progress. Same downloader as the Models page."""
    from churchtranslate.models.manager import _record_verified, status  # noqa: PLC0415

    done = []
    for it in needed_items(hw):
        st = status(it)
        if st["state"] in ("installed", "built_in"):
            done.append({"id": it.id, "state": "already here"})
            continue
        print(f"Downloading {it.name} ({it.size_bytes / 1e9:.1f} GB)…", flush=True)
        proc = subprocess.Popen([sys.executable, "-m", "churchtranslate.models.fetch", json.dumps(it.source)],
                                stdout=subprocess.PIPE, text=True)  # fmt: skip
        total, result = 0, {}
        last = -10
        for line in proc.stdout or []:
            with contextlib.suppress(ValueError):
                msg = json.loads(line)
                total = msg.get("total", total)
                got = msg.get("done", msg.get("new"))
                if got is not None and total:
                    pct = int(100 * got / total)
                    if pct >= last + 10:
                        print(f"  {pct}%", flush=True)
                        last = pct
                if "ok" in msg or "error" in msg:
                    result = msg
        proc.wait()
        if result.get("ok"):
            _record_verified(it.id, {"method": result.get("method", "")})
        done.append({"id": it.id, "state": "downloaded" if result.get("ok") else f"failed: {result.get('error')}"})
        print(f"  {done[-1]['state']}", flush=True)
    return done


def asr_device(model: str) -> dict[str, Any]:
    from churchtranslate.asr.providers import FasterWhisperProvider  # noqa: PLC0415

    p = FasterWhisperProvider(model)
    p.load()
    return {"device": p.device_used, "compute_type": p.compute_used, "beam_size": p.beam_size, "why": p.note}


def translation(model: str, sentences: int) -> dict[str, Any]:
    from churchtranslate.translation.bench import bench_model  # noqa: PLC0415

    fx = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sermon_20261104_eval.json"
    if not fx.is_file():  # the real sermon passages are private (not in the public project)
        return {"model": model, "skipped": "the private sermon test passages are not in this copy"}
    passages, left = [], sentences
    for p in json.loads(fx.read_text())["passages"]:
        if left <= 0:
            break
        passages.append(p | {"sentences": p["sentences"][:left]})
        left -= len(passages[-1]["sentences"])
    r = asyncio.run(bench_model(model, passages))
    rows = r.pop("rows")
    return r | {"examples": [{"en": x["en"], "ru": x["ru"], "flags": [f["code"] for f in x["flags"]]}
                             for x in rows]}  # fmt: skip


def voice() -> dict[str, Any]:
    from churchtranslate.tts.voices import BY_ID, build_engine  # noqa: PLC0415

    eng = build_engine(BY_ID["silero-xenia"])
    t0 = time.perf_counter()
    eng.load()
    load_s = time.perf_counter() - t0
    text = "Ибо так возлюбил Бог мир, что отдал Сына Своего Единородного."
    t0 = time.perf_counter()
    wav, sr = eng.synthesize(text)
    took = time.perf_counter() - t0
    return {"voice": "silero-xenia", "load_s": round(load_s, 2), "synth_s": round(took, 2),
            "audio_s": round(len(wav) / sr, 2), "rtf": round(took / (len(wav) / sr), 3)}  # fmt: skip


def run(out: Path, *, bench: bool, audio_path: Path | None, sentences: int, fetch: bool = False,
        audio_seconds: float = 180.0) -> dict[str, Any]:  # fmt: skip
    from churchtranslate.hardware.detect import default_asr, default_translation_model, detect_hardware  # noqa: PLC0415
    from churchtranslate.models.location import use_project_model_cache  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415
    from churchtranslate.translation.llama_cpp import BUILD, flavor, has_nvidia, server_path  # noqa: PLC0415

    use_project_model_cache()
    rep: dict[str, Any] = {"report": "ChurchTranslate doctor", "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "note": "Measured on this computer. Speech test audio is synthetic unless 'audio' says "
                                   "otherwise."}  # fmt: skip
    say = print
    say("Checking versions…")
    _check(rep, "versions", versions)
    say("Checking the computer…")
    hw = _check(rep, "hardware", detect_hardware)
    if hw is not None:
        rep["hardware"]["result"] = hw.model_dump(mode="json")
        _check(rep, "recommendation", lambda: recommend(hw).as_dict())
    say("Checking the NVIDIA graphics card…")
    _check(rep, "nvidia", nvidia)
    say("Checking audio inputs…")
    _check(rep, "audio", audio)
    say("Checking downloaded models…")
    _check(rep, "models", models)
    if fetch and hw is not None:
        say("Downloading what is missing…")
        _check(rep, "downloads", lambda: download(hw))
    fl = flavor(has_nvidia())
    _check(rep, "llama_cpp", lambda: {"build": BUILD, "flavor": fl, "server": str(server_path(fl)) if fl else None})
    if bench and hw is not None:
        provider, asr_model = default_asr(hw)
        if provider == "faster_whisper":
            say("Testing speech recognition on the graphics card…")
            _check(rep, "asr_device", lambda: asr_device(asr_model))
        say("Measuring speech recognition…")
        _check(rep, "asr_bench", lambda: asr(audio_path or FIXTURE, provider, asr_model, audio_seconds))
        say("Measuring translation (this loads the model; large models take a few minutes)…")
        _check(rep, "translation_bench", lambda: translation(default_translation_model(hw), sentences))
        say("Measuring the Russian voice…")
        _check(rep, "voice_bench", voice)
    failed = [k for k, v in rep.items() if isinstance(v, dict) and v.get("ok") is False]
    rep["summary"] = {"failed_checks": failed, "ok": not failed}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    say(f"\n{'All checks passed.' if not failed else 'Problems: ' + ', '.join(failed)}\nReport: {out}")
    return rep
