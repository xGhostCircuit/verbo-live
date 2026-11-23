"""Model manager (step 14). Offline: a fake Hugging Face cache folder and a fake download worker.
(The real download / pause / resume / SHA-256 path was checked against huggingface.co by hand: BENCHMARKS / STATUS.)"""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

import churchtranslate.models.manager as mm
from churchtranslate.asr.providers import resolve_model_files


@pytest.fixture
def cache(tmp_path, monkeypatch):
    c = tmp_path / "hub"
    c.mkdir()
    monkeypatch.setattr(mm, "hub_cache", lambda: c)
    monkeypatch.setattr(mm, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(mm, "hf_scan", lambda: {})
    return c


def fake_repo(cache, repo, files=("model.safetensors",)):
    snap = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc"
    snap.mkdir(parents=True)
    for f in files:
        (snap / f).write_bytes(b"x" * 10)


def test_inventory_lists_every_download_once_with_what_it_provides():
    items = {i.id: i for i in mm.inventory()}
    assert "translation:qwen3.6-35b-a3b" in items and "asr:whisper-large-v3-turbo" in items
    silero = items["voice:silero-v5"]
    assert silero.provides[:2] == ["silero-xenia", "silero-aidar"] and silero.license.startswith("CC BY-NC")
    assert len([i for i in items.values() if "silero-xenia" in i.provides]) == 1
    assert all(i.size_bytes > 0 for i in items.values() if i.source["type"] != "system")


def test_status_installed_partial_missing(cache, tmp_path):
    item = mm.Item("asr:x", "asr", "X", 1, "MIT", "", 100, 1.0, {"type": "hf", "repo": "org/x"})
    assert mm.status(item)["state"] == "missing"
    (cache / "models--org--x" / "snapshots" / "abc").mkdir(parents=True)
    assert mm.status(item, {"org/x": (50, ["abc"])})["state"] == "partial"
    (cache / "models--org--x" / "snapshots" / "abc" / "weights.npz").write_bytes(b"1")
    st = mm.status(item, {"org/x": (100, ["abc"])})
    assert st["state"] == "installed" and st["on_disk_bytes"] == 100 and st["verified"] is None
    f = tmp_path / "v.pt"
    files = mm.Item("voice:f", "voice", "F", 1, "x", "", 5, None, {"type": "files", "files": [["u", str(f), "s"]]})
    assert mm.status(files)["state"] == "missing"
    f.write_bytes(b"12345")
    assert mm.status(files) == {"state": "installed", "on_disk_bytes": 5, "verified": None}


def test_remove_refuses_a_model_in_use_and_deletes_otherwise(cache):
    fake_repo(cache, "org/x")
    m = mm.ModelManager(items=[mm.Item("asr:x", "asr", "X", 1, "MIT", "", 10, 1.0, {"type": "hf", "repo": "org/x"},
                                       ["x"])])  # fmt: skip
    with pytest.raises(ValueError, match="in use"):
        m.remove("asr:x", in_use={"x"})
    assert (cache / "models--org--x").exists()
    m.remove("asr:x", in_use=set())
    assert not (cache / "models--org--x").exists()


async def test_download_refused_without_disk_space(cache, monkeypatch):
    big = mm.Item("t:big", "translation", "Big", 1, "x", "", 50 * 10**9, 30, {"type": "hf", "repo": "o/b"})
    m = mm.ModelManager(items=[big])
    monkeypatch.setattr(m, "free_bytes", lambda: 10 * 10**9)
    with pytest.raises(ValueError, match="Not enough free disk space"):
        await m.start("t:big")


async def test_download_job_follows_the_worker_and_records_verification(cache, monkeypatch, tmp_path):
    """FAKE worker script (prints the real protocol) instead of downloading."""
    script = tmp_path / "fakefetch.py"
    script.write_text("import json,sys\nfor m in [{'total': 100}, {'new': 40}, {'new': 100}, {'done': 100},"
                      " {'verifying': True}, {'verified': 2}, {'ok': True, 'method': 'test'}]:\n"
                      "    print(json.dumps(m), flush=True)\n")  # fmt: skip
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*args, **kw):
        return await real_exec(sys.executable, str(script), **kw)

    monkeypatch.setattr(mm.asyncio, "create_subprocess_exec", fake_exec)
    seen = []
    item = mm.Item("asr:x", "asr", "X", 1, "MIT", "", 100, 1.0, {"type": "hf", "repo": "org/x"})
    m = mm.ModelManager(on_change=lambda j: seen.append(j["state"]), items=[item])
    monkeypatch.setattr(m, "free_bytes", lambda: 10**12)
    await m.start("asr:x")
    for _ in range(100):
        if m.jobs["asr:x"].state in ("done", "error"):
            break
        await asyncio.sleep(0.05)
    job = m.jobs["asr:x"]
    assert job.state == "done" and job.done_bytes == 100 and job.verified_files == 2
    assert "verifying" in seen
    assert json.loads((tmp_path / "models_verified.json").read_text())["asr:x"]["method"] == "test"


def test_missing_model_is_never_downloaded_silently(monkeypatch, tmp_path):
    monkeypatch.delenv("CT_ALLOW_AUTO_DOWNLOAD", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(mm.ModelNotDownloadedError, match="Open Models to download it"):
        resolve_model_files("org/not-here")
