"""Model manager (step 14, H4): every downloadable AI model, its status on this computer, and explicit downloads.

Items are DOWNLOADS (one Silero file serves 5 voices; one Qwen3-TTS model serves 9), each listing what it provides.
Downloads run in a separate process (`models/fetch.py`) so Pause simply stops it; Resume continues from the partial
files. Large files are checked against Hugging Face's published SHA-256 (Silero/Piper: our pinned SHA-256) and the
result is recorded, so "verified" shows offline too. Nothing downloads without the operator asking (or confirming in
the setup wizard): loading a missing model raises ModelNotDownloaded with a clear message.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from churchtranslate.paths import data_dir

log = logging.getLogger(__name__)
Kind = Literal["translation", "asr", "voice"]
DISK_MARGIN_BYTES = 2 * 1024**3  # never fill the disk completely
CONFIRM_ABOVE_BYTES = 1024**3  # the UI asks before downloads larger than 1 GB


class ModelNotDownloadedError(RuntimeError):
    """A model is needed but not on this computer. Downloads are explicit (Models page / setup wizard)."""


@dataclass
class Item:
    id: str
    kind: Kind
    name: str
    rank: int
    license: str
    summary: str
    size_bytes: int  # expected download size
    memory_gb: float | None
    source: dict[str, Any]  # {"type": "hf", "repo", "file"?} | {"type": "files", "files": [[url, path, sha]]} | system
    provides: list[str] = field(default_factory=list)  # ids of voices / models this download serves
    provides_names: list[str] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)
    caution: str | None = None
    tested_here: bool = True  # measured on this platform (Windows variants: not yet)


# ------------------------------------------------------------------ inventory


def hub_cache() -> Path:
    from huggingface_hub import constants  # noqa: PLC0415

    return Path(constants.HF_HUB_CACHE)


def _repo_dir(repo: str) -> Path:
    return hub_cache() / ("models--" + repo.replace("/", "--"))


def local_snapshot(repo: str, file: str | None = None) -> Path | None:
    """The downloaded copy of a Hugging Face model (folder), or None. Reads refs/main if present, else the newest
    snapshot holding `file` - older downloads did not record "main" (found at step 16)."""
    d = _repo_dir(repo)
    snaps = d / "snapshots"
    if not snaps.is_dir():
        return None
    ref = d / "refs" / "main"
    cands = []
    if ref.is_file() and (snaps / ref.read_text().strip()).is_dir():
        cands.append(snaps / ref.read_text().strip())
    cands += sorted((s for s in snaps.iterdir() if s.is_dir()), key=lambda s: s.stat().st_mtime, reverse=True)
    probe = file or "model.bin"
    for s in cands:
        if (s / probe).exists() or (file is None and any(s.iterdir())):
            return s
    return None


def inventory() -> list[Item]:
    from churchtranslate.models.catalog import by_task, variant_for  # noqa: PLC0415
    from churchtranslate.tts.engines import (  # noqa: PLC0415
        PIPER_SHA256,
        PIPER_URL,
        SILERO_SHA256,
        SILERO_URL,
        voice_models_dir,
    )
    from churchtranslate.tts.voices import VOICES  # noqa: PLC0415
    from churchtranslate.tts.voices_en import ENGLISH_VOICES, PIPER_EN_SHA256, PIPER_EN_URL  # noqa: PLC0415

    items: list[Item] = []
    for task in ("translation", "asr"):
        for e in by_task(task):  # type: ignore[arg-type]
            v = variant_for(e)
            if v is None:
                continue
            src: dict[str, Any] = {"type": "hf", "repo": v.repo} | ({"file": v.file} if v.file else {})
            items.append(Item(f"{task}:{e.id}", task, e.name, e.rank, e.license, e.summary,  # type: ignore[arg-type]
                              int(v.size_gb * 1e9), e.memory_gb, src, [e.id], [e.name], dict(e.measured),
                              e.caution, v.verified))  # fmt: skip
    if (eng := engine_item()) is not None:
        items.append(eng)
    groups: dict[str, Item] = {}
    vdir = voice_models_dir()
    # Russian voices first (unchanged order), then the English voices for Russian → English (RE6)
    for voice in [*sorted(VOICES, key=lambda x: x.rank), *sorted(ENGLISH_VOICES, key=lambda x: x.rank)]:
        if not voice.available_here():
            continue
        if voice.engine == "piper" and voice.language == "en":
            f = voice.params["file"]
            loc, spk, q = f.split("-")
            key, name = f"piper-{f}", voice.name
            src = {"type": "files", "files": [[PIPER_EN_URL.format(loc=loc, spk=spk, q=q, name=f, ext=ext),
                                               str(vdir / "piper" / f"{f}.{ext}"), PIPER_EN_SHA256[(f, ext)]]
                                              for ext in ("onnx", "onnx.json")]}  # fmt: skip
        elif voice.params.get("model_type") == "kokoro" and sys.platform != "darwin":  # Windows: Kokoro ONNX (RE11)
            from churchtranslate.tts.voices_en import KOKORO_ONNX_SHA256, KOKORO_ONNX_URL  # noqa: PLC0415

            key, name = "kokoro-onnx", "Kokoro-82M English voices (ONNX)"
            src = {"type": "files", "files": [[KOKORO_ONNX_URL.format(name=n), str(vdir / "kokoro-onnx" / n), sha]
                                              for n, sha in KOKORO_ONNX_SHA256.items()]}  # fmt: skip
        elif voice.engine == "silero":
            key, src = "silero-v5", {"type": "files", "files": [[SILERO_URL, str(vdir / "silero" / "v5_ru.pt"),
                                                                    SILERO_SHA256]]}  # fmt: skip
            name = "Silero v5 Russian voices"
        elif voice.engine == "piper":
            spk = voice.params["speaker"]
            key, name = f"piper-{spk}", voice.name
            src = {"type": "files", "files": [[PIPER_URL.format(v=spk, ext=ext),
                                               str(vdir / "piper" / f"ru_RU-{spk}-medium.{ext}"),
                                               PIPER_SHA256[(spk, ext)]] for ext in ("onnx", "onnx.json")]}  # fmt: skip
        elif voice.engine == "macos":
            key, name, src = "macos-say", "macOS system voice", {"type": "system"}
        else:
            repo = voice.params.get("repo") or voice.params.get("options", {}).get("repo")
            if not repo:
                continue
            key, name, src = repo, repo.split("/")[-1], {"type": "hf", "repo": repo}
        it = groups.get(key)
        if it is None:
            rank = voice.rank + (100 if voice.language == "en" else 0)
            it = Item(f"voice:{key}", "voice", name, rank, voice.license, voice.summary,
                      voice.download_mb * 1_000_000, None, src)  # fmt: skip
            groups[key] = it
            items.append(it)
        it.provides.append(voice.id)
        it.provides_names.append(voice.name)
    return items


LLAMA_ENGINE = "llama.cpp"  # what the engine item "provides" (readiness role "translation engine")


def needs_llama_engine() -> bool:
    from churchtranslate.models.catalog import by_task, variant_for  # noqa: PLC0415

    return any((v := variant_for(e)) is not None and v.runtime == "llama_cpp" for e in by_task("translation"))


def engine_item(nvidia: bool | None = None) -> Item | None:
    """The official llama.cpp build, when this platform translates with GGUF models (Windows)."""
    from churchtranslate.translation import llama_cpp as L  # noqa: PLC0415

    if not needs_llama_engine():
        return None
    fl = L.flavor(L.has_nvidia_cached() if nvidia is None else nvidia)
    if fl is None:
        return None
    gpu = "NVIDIA graphics card" if fl == "win-cuda" else "processor (no NVIDIA card found)"
    return Item("engine:llama.cpp", "translation", f"llama.cpp translation engine ({L.BUILD})", 0, "MIT",
                f"Runs every translation model on this computer, using the {gpu}. Official build, checked.",
                L.download_size(fl), None, {"type": "files", "files": L.download_files(fl)}, [LLAMA_ENGINE],
                ["llama.cpp"], tested_here=fl == "macos-arm64")  # fmt: skip


def hf_scan() -> dict[str, tuple[int, list[str]]]:
    """repo id -> (bytes on disk, revision hashes). Understands every cache layout, incl. a shared blob store."""
    from huggingface_hub import scan_cache_dir  # noqa: PLC0415

    try:
        info = scan_cache_dir(hub_cache())
    except Exception:  # noqa: BLE001 - empty or missing cache
        return {}
    return {r.repo_id: (r.size_on_disk, [rev.commit_hash for rev in r.revisions]) for r in info.repos}


def _hf_state(repo: str, file: str | None, scan: dict[str, tuple[int, list[str]]]) -> tuple[str, int]:
    """("installed" | "partial" | "missing", bytes on disk)."""
    d = _repo_dir(repo)
    on_disk = scan.get(repo, (0, []))[0]
    if not d.is_dir():
        return "missing", 0
    snaps = [s for s in (d / "snapshots").glob("*") if s.is_dir()] if (d / "snapshots").is_dir() else []
    if file:
        complete = any((s / file).exists() for s in snaps)
    else:
        complete = any(any(s.glob("*.safetensors")) or any(s.glob("*.npz")) or any(s.glob("*.bin"))
                       or any(s.glob("*.gguf")) for s in snaps)  # fmt: skip
    if complete:
        return "installed", on_disk
    return ("partial" if on_disk else "missing"), on_disk


def verified_record() -> dict[str, Any]:
    p = data_dir() / "models_verified.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _record_verified(item_id: str, info: dict[str, Any]) -> None:
    p = data_dir() / "models_verified.json"
    rec = verified_record() | {item_id: info | {"at": time.strftime("%Y-%m-%d %H:%M")}}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(p)


def status(item: Item, scan: dict[str, tuple[int, list[str]]] | None = None) -> dict[str, Any]:
    src = item.source
    if src["type"] == "system":
        state, on_disk = "built_in", 0
    elif src["type"] == "files":
        files = [Path(f[1]) for f in src["files"]]
        have = [f for f in files if f.exists()]
        on_disk = sum(f.stat().st_size for f in have)
        part = any(f.with_suffix(f.suffix + ".part").exists() for f in files)
        state = "installed" if len(have) == len(files) else "partial" if have or part else "missing"
    else:
        state, on_disk = _hf_state(src["repo"], src.get("file"), hf_scan() if scan is None else scan)
    v = verified_record().get(item.id)
    return {"state": state, "on_disk_bytes": on_disk, "verified": v if state == "installed" else None}


# ------------------------------------------------------------------ downloads


@dataclass
class Job:
    item_id: str
    state: Literal["starting", "downloading", "verifying", "done", "paused", "error"] = "starting"
    done_bytes: int = 0
    total_bytes: int = 0
    bytes_per_s: float = 0.0
    error: str | None = None
    started: float = field(default_factory=time.time)
    verified_files: int = 0


class ModelManager:
    def __init__(self, on_change: Callable[[dict[str, Any]], None] = lambda _d: None,
                 items: list[Item] | None = None) -> None:  # fmt: skip
        self.on_change = on_change
        self.jobs: dict[str, Job] = {}
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._items: dict[str, Item] | None = {i.id: i for i in items} if items is not None else None

    def items(self) -> dict[str, Item]:
        if self._items is None:
            self._items = {i.id: i for i in inventory()}
        return self._items

    def free_bytes(self) -> int:
        d = hub_cache()
        d.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(d).free

    def describe(self, in_use: set[str], recommended: set[str]) -> dict[str, Any]:
        out = []
        scan = hf_scan()
        for it in self.items().values():
            st = status(it, scan)
            job = self.jobs.get(it.id)
            out.append(asdict(it) | st | {
                "in_use": bool(in_use & set(it.provides)), "recommended": bool(recommended & set(it.provides)),
                "job": asdict(job) if job and job.state not in ("done",) else None,
                "remaining_bytes": max(0, it.size_bytes - st["on_disk_bytes"]) if st["state"] != "installed" else 0,
            })  # fmt: skip
        return {"items": out, "cache_dir": str(hub_cache()), "free_bytes": self.free_bytes(),
                "confirm_above_bytes": CONFIRM_ABOVE_BYTES}  # fmt: skip

    def _emit(self, job: Job) -> None:
        self.on_change(asdict(job))

    async def start(self, item_id: str) -> Job:
        it = self.items().get(item_id)
        if it is None:
            raise KeyError(item_id)
        if it.source["type"] == "system":
            raise ValueError("This voice is part of the operating system; nothing to download.")
        if (j := self.jobs.get(item_id)) and j.state in ("starting", "downloading", "verifying"):
            return j
        st = status(it)
        need = max(0, it.size_bytes - st["on_disk_bytes"])
        if need + DISK_MARGIN_BYTES > self.free_bytes():
            raise ValueError(f"Not enough free disk space: needs {need / 1024**3:.1f} GB plus 2 GB to spare, "
                             f"{self.free_bytes() / 1024**3:.1f} GB free.")  # fmt: skip
        job = Job(item_id, total_bytes=it.size_bytes, done_bytes=st["on_disk_bytes"])
        self.jobs[item_id] = job
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "churchtranslate.models.fetch", json.dumps(it.source),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        self._procs[item_id] = proc
        asyncio.create_task(self._watch(it, job, proc), name=f"fetch {item_id}")  # noqa: RUF006 - tracked by job
        self._emit(job)
        return job

    async def _watch(self, it: Item, job: Job, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout
        base = job.done_bytes  # already on disk when this run started (Resume)
        last = (time.time(), job.done_bytes)
        async for raw in proc.stdout:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if "total" in msg:
                job.total_bytes = int(msg["total"])
            if "done" in msg or "new" in msg:
                now = time.time()
                job.done_bytes = int(msg["done"]) if "done" in msg else min(job.total_bytes, base + int(msg["new"]))
                if now - last[0] >= 1.0:
                    job.bytes_per_s = max(0.0, (job.done_bytes - last[1]) / (now - last[0]))
                    last = (now, job.done_bytes)
                job.state = "downloading"
            if msg.get("verifying"):
                job.state = "verifying"
            if "verified" in msg:
                job.verified_files = int(msg["verified"])
            if msg.get("ok"):
                job.state = "done"
                _record_verified(it.id, {"files_checked": job.verified_files, "method": msg.get("method", "")})
            if "error" in msg:
                job.state, job.error = "error", str(msg["error"])[:400]
            self._emit(job)
        await proc.wait()
        self._procs.pop(it.id, None)
        if job.state in ("starting", "downloading", "verifying"):
            job.state = "paused" if proc.returncode in (-15, -9, 143) else "error"
            if job.state == "error":
                job.error = job.error or f"Download stopped (exit {proc.returncode})."
        self._emit(job)

    async def pause(self, item_id: str) -> None:
        proc = self._procs.get(item_id)
        if proc and proc.returncode is None:
            proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), 10)

    def remove(self, item_id: str, in_use: set[str]) -> None:
        it = self.items()[item_id]
        if in_use & set(it.provides):
            raise ValueError("This model is in use. Choose another one in Settings first.")
        if item_id in self._procs:
            raise ValueError("Pause the download first.")
        if it.source["type"] == "files":
            for f in it.source["files"]:
                for p in (Path(f[1]), Path(f[1] + ".part")):
                    p.unlink(missing_ok=True)
        elif it.source["type"] == "hf":
            from huggingface_hub import scan_cache_dir  # noqa: PLC0415

            revs = hf_scan().get(it.source["repo"], (0, []))[1]
            if revs:  # deletes the model's files, incl. shared blobs no other model uses
                scan_cache_dir(hub_cache()).delete_revisions(*revs).execute()
            d = _repo_dir(it.source["repo"])
            if d.is_dir():
                shutil.rmtree(d)
        rec = verified_record()
        if rec.pop(item_id, None) is not None:
            p = data_dir() / "models_verified.json"
            p.write_text(json.dumps(rec, indent=1))
        self.jobs.pop(item_id, None)

    async def close(self) -> None:
        for item_id in list(self._procs):
            await self.pause(item_id)
