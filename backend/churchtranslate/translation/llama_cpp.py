"""llama.cpp translation engine (step 16): the Windows path, also runnable on a Mac for development.

The official llama.cpp build is downloaded like a model (Models page), pinned to one release and checked against the
SHA-256 GitHub publishes for it. `llama-server` runs as a child process bound to 127.0.0.1 on a free port (never
reachable from the network) with the GGUF model from the Hugging Face cache; ChurchTranslate talks to it through the
local OpenAI-compatible API. One server per model; it is stopped with the engine. A server left behind by a crash is
stopped at the next start (pid file), and on Windows a job object ends it if ChurchTranslate dies.

Verified on Apple Silicon (Metal build). NVIDIA/CUDA build: code only until run on the owner's Windows PC.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import socket
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

from churchtranslate.paths import data_dir
from churchtranslate.translation.providers import Completion, OpenAICompatibleTranslator, TranslatorError

log = logging.getLogger(__name__)

BUILD = "b11929"  # 2026-10-27; pinned, upgraded deliberately
_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
# flavor -> [(file name, sha256 published by GitHub, size)]
ASSETS: dict[str, list[tuple[str, str, int]]] = {
    "win-cuda": [
        (f"llama-{BUILD}-bin-win-cuda-12.4-x64.zip",
         "ca1782bdf0031d4605975a2e616f49fa64518d3c383927a6be4eb1c325120b1a", 279_418_899),
        ("cudart-llama-bin-win-cuda-12.4-x64.zip",
         "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", 391_443_627),
    ],
    "win-cpu": [
        (f"llama-{BUILD}-bin-win-cpu-x64.zip",
         "39d7adde2cdf758a1af7f9f150a71d16dc0392acd1890c3e9ea31549ebb901b1", 24_231_124),
    ],
    "macos-arm64": [
        (f"llama-{BUILD}-bin-macos-arm64.tar.gz",
         "f5e74fddd486ef39565ef00fa718f68f5068665b8c403598efda7192a63cc741", 16_306_378),
    ],
}  # fmt: skip
CUDA_12_4_MIN_DRIVER = 551.61  # NVIDIA: oldest Windows driver for CUDA 12.4
CONTEXT_TOKENS = 8192
START_TIMEOUT_S = 600.0  # a 20 GB model from a slow disk


def flavor(has_nvidia: bool) -> str | None:
    if sys.platform == "win32":
        return "win-cuda" if has_nvidia else "win-cpu"
    if sys.platform == "darwin" and os.uname().machine == "arm64":
        return "macos-arm64"
    return None


def runtime_dir() -> Path:
    from churchtranslate.tts.engines import voice_models_dir  # noqa: PLC0415 - models folder (external drive here)

    return voice_models_dir() / "llama.cpp"


def download_files(fl: str) -> list[list[str]]:
    """[[url, destination, sha256]] for models/fetch.py (resumable, checked)."""
    return [[_URL + name, str(runtime_dir() / name), sha] for name, sha, _size in ASSETS[fl]]


def download_size(fl: str) -> int:
    return sum(size for _n, _s, size in ASSETS[fl])


def _exe() -> str:
    return "llama-server.exe" if sys.platform == "win32" else "llama-server"


def install_dir(fl: str) -> Path:
    return runtime_dir() / f"{BUILD}-{fl}"


def server_path(fl: str) -> Path | None:
    """Path to llama-server, unpacking the downloaded archives the first time. None if not downloaded."""
    archives = [runtime_dir() / name for name, _sha, _size in ASSETS[fl]]
    if not all(a.exists() for a in archives):
        return None
    dest = install_dir(fl)
    done = dest / ".unpacked"
    if not done.exists():
        dest.mkdir(parents=True, exist_ok=True)
        for a in archives:
            if a.suffix == ".zip":
                with zipfile.ZipFile(a) as z:
                    z.extractall(dest)
            else:
                with tarfile.open(a) as t:
                    t.extractall(dest, filter="data")
        done.write_text(BUILD)
    found = next(iter(sorted(dest.rglob(_exe()))), None)
    if found and sys.platform != "win32":
        found.chmod(0o755)
    return found


def gguf_path(repo: str, file: str) -> Path | None:
    from churchtranslate.models.manager import local_snapshot  # noqa: PLC0415

    snap = local_snapshot(repo, file)
    return snap / file if snap else None


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def command(server: Path, model: Path, port: int, gpu: bool) -> list[str]:
    cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(CONTEXT_TOKENS), "-np", "1", "--jinja", "--no-webui", "--reasoning-budget", "0"]  # fmt: skip
    if not gpu:
        cmd += ["-ngl", "0"]  # otherwise llama.cpp fits as many layers on the GPU as its memory allows
    return cmd


# ------------------------------------------------------------------ leftover servers


def _pid_file() -> Path:
    return data_dir() / "llama-server.pid"


def _stop_leftover() -> None:
    """A server from a run that crashed would hold GPU memory: stop it (only if it is really llama-server)."""
    p = _pid_file()
    try:
        pid = int(p.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return
    with contextlib.suppress(Exception):
        import psutil  # noqa: PLC0415

        proc = psutil.Process(pid)
        if "llama-server" in proc.name():
            proc.kill()
            log.warning("Stopped a llama-server left over from an earlier run (pid %d).", pid)
    p.unlink(missing_ok=True)


def _windows_kill_with_parent(pid: int) -> Any:
    """Put the child in a job object that is closed (and the child killed) when this process ends. Windows only."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]  # fmt: skip

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("p", ctypes.c_size_t), ("q", ctypes.c_size_t),
                    ("r", ctypes.c_size_t), ("s", ctypes.c_size_t)]  # fmt: skip

    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # 9 = ExtendedLimitInformation
    handle = k32.OpenProcess(0x0001 | 0x0100, False, pid)  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
    k32.AssignProcessToJobObject(job, handle)
    k32.CloseHandle(handle)
    return job  # keep the handle open for the life of this process


# ------------------------------------------------------------------ translator


class LlamaServerTranslator:
    """Translator protocol over a llama-server child process (local only)."""

    name = "llama_cpp"

    def __init__(self, repo: str, file: str, *, has_nvidia: bool, timeout_s: float = 60.0) -> None:
        self.repo, self.file, self.has_nvidia, self.timeout_s = repo, file, has_nvidia, timeout_s
        self.model = repo  # shown in status and the session summary, like the other translators
        self.proc: subprocess.Popen[bytes] | None = None
        self._client: OpenAICompatibleTranslator | None = None
        self._job: Any = None
        self.load_s: float | None = None
        self.log_path = data_dir() / "llama-server.log"

    async def start(self) -> None:
        fl = flavor(self.has_nvidia)
        if fl is None:
            raise TranslatorError("llama.cpp is not available for this computer.")
        server = await asyncio.to_thread(server_path, fl)
        if server is None:
            raise TranslatorError("The llama.cpp translation engine is not downloaded yet (Models page).")
        model = gguf_path(self.repo, self.file)
        if model is None:
            raise TranslatorError(f"{self.file} is not downloaded yet (Models page).")
        await asyncio.to_thread(_stop_leftover)
        port = free_port()
        t0 = time.perf_counter()
        logf = self.log_path.open("ab")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined]
        cmd = command(server, model, port, gpu=fl != "win-cpu")
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)  # fmt: skip
        logf.close()
        _pid_file().write_text(f"{self.proc.pid} {BUILD}")
        if sys.platform == "win32":
            with contextlib.suppress(Exception):
                self._job = _windows_kill_with_parent(self.proc.pid)
        base = f"http://127.0.0.1:{port}"
        await self._wait_ready(base)
        self.load_s = time.perf_counter() - t0
        self._client = OpenAICompatibleTranslator(base, self.file, timeout_s=self.timeout_s)
        self._client.extra = {"chat_template_kwargs": {"enable_thinking": False}}
        log.info("llama-server ready in %.1f s (%s)", self.load_s, self.file)

    async def _wait_ready(self, base: str) -> None:
        import httpx  # noqa: PLC0415

        deadline = time.monotonic() + START_TIMEOUT_S
        async with httpx.AsyncClient(timeout=2.0) as c:
            while time.monotonic() < deadline:
                if self.proc is None or self.proc.poll() is not None:
                    raise TranslatorError(f"llama-server stopped while loading the model: {self.last_log()}")
                with contextlib.suppress(httpx.HTTPError):
                    if (await c.get(f"{base}/health")).status_code == 200:
                        return
                await asyncio.sleep(0.5)
        await self.stop()
        raise TranslatorError("llama-server did not finish loading the model in time.")

    def last_log(self, lines: int = 6) -> str:
        try:
            tail = self.log_path.read_text(errors="replace").strip().splitlines()[-lines:]
        except OSError:
            return ""
        return " | ".join(tail)

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        if self._client is None or self.proc is None or self.proc.poll() is not None:
            raise TranslatorError("llama-server is not running.")
        try:
            return await self._client.complete(messages, max_tokens)
        except TranslatorError:
            raise
        except Exception as exc:
            raise TranslatorError(f"llama-server: {exc}") from exc

    async def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                await asyncio.to_thread(p.wait, 10)
            except subprocess.TimeoutExpired:
                p.kill()
        _pid_file().unlink(missing_ok=True)


def build_translator(model: str, *, has_nvidia: bool, timeout_s: float = 60.0, runtime: str | None = None) -> Any:
    """The translator for a model id: llama.cpp for GGUF variants (Windows; `runtime="llama_cpp"` forces it on a Mac
    for development), the MLX worker otherwise."""
    from churchtranslate.models.catalog import find_by_repo  # noqa: PLC0415
    from churchtranslate.translation.providers import LocalWorkerTranslator  # noqa: PLC0415

    entry = find_by_repo(model)
    variants = [v for v in ((entry.mac, entry.windows) if entry else ()) if v]
    gguf = next((v for v in variants if v.runtime == "llama_cpp"), None)
    if gguf is not None and gguf.file and (runtime == "llama_cpp" or model == gguf.repo):
        return LlamaServerTranslator(gguf.repo, gguf.file, has_nvidia=has_nvidia, timeout_s=timeout_s)
    return LocalWorkerTranslator(model, timeout_s=timeout_s)


def has_nvidia() -> bool:
    from churchtranslate.hardware.detect import detect_nvidia  # noqa: PLC0415

    return bool(detect_nvidia())


@functools.cache
def has_nvidia_cached() -> bool:
    return has_nvidia()
