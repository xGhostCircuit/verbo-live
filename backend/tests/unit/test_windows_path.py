"""Windows path (step 16): llama.cpp engine, faster-whisper device choice, model files, doctor.

No NVIDIA hardware here: the llama-server process is a FAKE (a tiny Python HTTP server speaking the same API), and
faster-whisper's GPU is faked. The real binaries and the GPU are exercised by the Windows test kit (doctor)."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest

from churchtranslate import doctor
from churchtranslate.asr import providers as P
from churchtranslate.models import catalog, manager
from churchtranslate.translation import llama_cpp as L
from churchtranslate.translation.providers import LocalWorkerTranslator

FAKE_SERVER = r"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, seen = int(sys.argv[1]), sys.argv[2]
t0 = time.time()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body):
        b = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200 if time.time() - t0 > 0.6 else 503, {"status": "ok"})  # "loading model" first
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        open(seen, "w").write(json.dumps(req))
        self._send(200, {"choices": [{"message": {"content": "Привет."}, "finish_reason": "stop"}],
                         "usage": {"completion_tokens": 3},
                         "timings": {"prompt_ms": 41.5, "predicted_per_second": 88.0}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "data_dir", lambda: tmp_path)
    return tmp_path


def test_server_is_local_only_and_gpu_layers_are_left_to_llama_cpp():
    cmd = L.command(Path("llama-server"), Path("m.gguf"), 5555, gpu=True)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and "-ngl" not in cmd
    assert cmd[cmd.index("--reasoning-budget") + 1] == "0"  # no hidden "thinking" before the translation
    assert L.command(Path("s"), Path("m"), 1, gpu=False)[-2:] == ["-ngl", "0"]


def test_flavor_and_pinned_downloads(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert L.flavor(True) == "win-cuda" and L.flavor(False) == "win-cpu"
    files = L.download_files("win-cuda")
    assert len(files) == 2 and all(f"/{L.BUILD}/" in u and len(sha) == 64 for u, _d, sha in files)
    assert L.download_size("win-cuda") > 600_000_000


def test_archives_are_unpacked_once(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "runtime_dir", lambda: tmp_path)
    monkeypatch.setattr(L, "ASSETS", {"win-cuda": [("a.zip", "x", 1), ("cudart.zip", "y", 1)],
                                      "macos-arm64": [("m.tar.gz", "z", 1)]})  # fmt: skip
    monkeypatch.setattr(L, "_exe", lambda: "llama-server.exe")
    assert L.server_path("win-cuda") is None  # not downloaded
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("llama-server.exe", "MZ")
    with zipfile.ZipFile(tmp_path / "cudart.zip", "w") as z:
        z.writestr("cudart64_12.dll", "MZ")
    p = L.server_path("win-cuda")
    assert p is not None and p.name == "llama-server.exe" and (p.parent / "cudart64_12.dll").exists()
    monkeypatch.setattr(L, "_exe", lambda: "llama-server")
    src = tmp_path / "llama-server"
    src.write_text("#!/bin/sh\n")
    with tarfile.open(tmp_path / "m.tar.gz", "w:gz") as t:
        t.add(src, arcname="build/llama-server")
    assert L.server_path("macos-arm64") == L.install_dir("macos-arm64") / "build" / "llama-server"


def test_gguf_models_use_llama_cpp_and_mlx_models_the_mlx_worker():
    t = L.build_translator("unsloth/Qwen3.5-9B-GGUF", has_nvidia=True)
    assert isinstance(t, L.LlamaServerTranslator) and t.file == "Qwen3.5-9B-Q4_K_M.gguf"
    assert isinstance(L.build_translator("mlx-community/Qwen3.5-9B-4bit", has_nvidia=False), LocalWorkerTranslator)
    forced = L.build_translator("mlx-community/Qwen3.5-9B-4bit", has_nvidia=False, runtime="llama_cpp")
    assert isinstance(forced, L.LlamaServerTranslator)


def test_windows_model_list_has_the_engine_and_speech_models(monkeypatch):
    monkeypatch.setattr(catalog, "platform_key", lambda: "windows")
    monkeypatch.setattr(L, "flavor", lambda nvidia: "win-cuda" if nvidia else "win-cpu")
    eng = manager.engine_item(nvidia=True)
    assert eng is not None and eng.provides == [manager.LLAMA_ENGINE] and len(eng.source["files"]) == 2
    assert "NVIDIA" in eng.summary and not eng.tested_here
    ids = {it.id for it in manager.inventory()}
    assert {"engine:llama.cpp", "asr:whisper-large-v3-turbo", "asr:whisper-small"} <= ids


def _snapshot(cache: Path, repo: str, rev: str, file: str) -> Path:
    d = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    d.mkdir(parents=True)
    (d / file).write_text("x")
    return d


def test_downloaded_models_are_found_with_or_without_the_main_ref(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "hub_cache", lambda: tmp_path)
    assert manager.local_snapshot("a/b", "model.bin") is None
    snap = _snapshot(tmp_path, "a/b", "abc123", "model.bin")
    assert manager.local_snapshot("a/b", "model.bin") == snap  # older downloads: no refs/main
    newer = _snapshot(tmp_path, "a/b", "def456", "model.bin")
    ref = tmp_path / "models--a--b" / "refs" / "main"
    ref.parent.mkdir()
    ref.write_text("abc123")
    assert manager.local_snapshot("a/b", "model.bin") == snap and newer.exists()  # refs/main wins
    assert manager.local_snapshot("a/b", "other.gguf") is None


async def test_llama_server_lifecycle_against_a_fake_server(data, tmp_path, monkeypatch):
    fake = tmp_path / "fake_server.py"
    fake.write_text(FAKE_SERVER)
    seen = tmp_path / "request.json"
    monkeypatch.setattr(L, "server_path", lambda _fl: fake)
    monkeypatch.setattr(L, "gguf_path", lambda _r, _f: tmp_path / "m.gguf")
    monkeypatch.setattr(L, "command", lambda _s, _m, port, gpu: [sys.executable, str(fake), str(port), str(seen)])
    tr = L.LlamaServerTranslator("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", has_nvidia=False)
    await tr.start()
    try:
        assert tr.load_s is not None and tr.load_s >= 0.5  # waited for /health to say ready
        assert (data / "llama-server.pid").read_text().split()[0] == str(tr.proc.pid)  # type: ignore[union-attr]
        c = await tr.complete([{"role": "user", "content": "Hello."}], max_tokens=20)
        assert c.text == "Привет." and c.first_token_ms == 41.5 and c.generation_tps == 88.0
        req = json.loads(seen.read_text())
        assert req["chat_template_kwargs"] == {"enable_thinking": False} and req["temperature"] == 0
    finally:
        proc = tr.proc
        await tr.stop()
    assert proc is not None and proc.poll() is not None and not (data / "llama-server.pid").exists()


async def test_a_server_that_dies_while_loading_reports_its_log(data, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "server_path", lambda _fl: tmp_path / "x")
    monkeypatch.setattr(L, "gguf_path", lambda _r, _f: tmp_path / "m.gguf")
    monkeypatch.setattr(L, "command", lambda *_a, **_k: [sys.executable, "-c", "print('CUDA error: out of memory')"])
    tr = L.LlamaServerTranslator("r", "f.gguf", has_nvidia=True)
    with pytest.raises(L.TranslatorError, match="out of memory"):
        await tr.start()


async def test_missing_downloads_say_where_to_get_them(data, monkeypatch):
    monkeypatch.setattr(L, "server_path", lambda _fl: None)
    with pytest.raises(L.TranslatorError, match="Models page"):
        await L.LlamaServerTranslator("r", "f.gguf", has_nvidia=True).start()


def test_leftover_pid_of_another_program_is_not_killed(data):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        (data / "llama-server.pid").write_text(f"{other.pid} b0")
        L._stop_leftover()  # noqa: SLF001
        assert other.poll() is None and not (data / "llama-server.pid").exists()
    finally:
        other.kill()


def test_speech_falls_back_to_the_cpu_when_the_gpu_fails(monkeypatch, tmp_path):
    calls = []

    class FakeWhisper:  # FAKE faster_whisper.WhisperModel
        def __init__(self, model, device, compute_type, **_kw):
            calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(P, "cuda_works", lambda _m: (True, "GPU check passed"))
    p = P.FasterWhisperProvider(str(tmp_path))  # a local folder: no cache lookup
    p.load()
    assert calls == [("cuda", "float16"), ("cpu", "int8")]  # int8 on the GPU dropped Russian speech
    assert p.device_used == "cpu" and p.beam_size == 1 and "cublas64_12.dll" in p.note

    calls.clear()
    monkeypatch.setattr(P, "cuda_works", lambda _m: (False, "no CUDA device visible to CTranslate2"))
    p = P.FasterWhisperProvider(str(tmp_path))
    p.load()
    assert calls == [("cpu", "int8")] and "no CUDA device" in p.note


def test_speech_model_not_downloaded_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=object))
    monkeypatch.setattr(manager, "hub_cache", lambda: tmp_path)
    with pytest.raises(manager.ModelNotDownloadedError, match="Models page"):
        P.FasterWhisperProvider("Systran/faster-whisper-small.en").load()


def test_doctor_quick_writes_a_report(tmp_path, monkeypatch):
    monkeypatch.setenv("CT_DATA_DIR", str(tmp_path / "data"))
    rep = doctor.run(tmp_path / "r.json", bench=False, audio_path=None, sentences=1)
    saved = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert {"versions", "hardware", "nvidia", "audio", "models", "llama_cpp", "summary"} <= set(saved)
    assert saved["versions"]["result"]["python"] and rep["summary"]["ok"] == (not rep["summary"]["failed_checks"])


def test_llama_translator_names_its_model_like_the_other_translators():
    """Live status and session stop read translator.model; without it Stop crashed on Windows (2026-12-07)."""
    tr = L.LlamaServerTranslator("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", has_nvidia=True)
    assert tr.model == "unsloth/Qwen3.5-9B-GGUF"


def test_windows_download_includes_the_voices_of_both_directions(monkeypatch):
    """The Windows installer downloads what the app needs; Russian → English must not lack its English voice."""
    from churchtranslate.tts.voices_en import default_voice_en  # noqa: PLC0415

    hw = __import__("churchtranslate.hardware.detect", fromlist=["x"]).detect_hardware()
    monkeypatch.setattr(doctor, "sys", types.SimpleNamespace(platform="win32"))
    provided = {p for it in doctor.needed_items(hw) for p in it.provides}
    assert default_voice_en().id in provided


def test_windows_installer_carries_the_app_data_and_downloads_the_ai():
    root = Path(__file__).resolve().parents[3]
    build = (root / "scripts" / "package" / "build_windows.sh").read_text()
    assert '"$ROOT/data/bible" "$ROOT/data/glossary" "$A/data/"' in build  # Bibles + church-word lists
    install = (root / "scripts" / "package" / "windows" / "Install.ps1").read_text()
    assert "doctor --quick --download" in install
