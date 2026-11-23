"""Download worker for the model manager (its own process: stopping it = Pause; running again = Resume).

    python -m churchtranslate.models.fetch '{"type": "hf", "repo": "...", "file": null}'
    python -m churchtranslate.models.fetch '{"type": "files", "files": [[url, dest, sha256], ...]}'

Prints one JSON object per line: {"total": n}, {"new": bytes written by this run}, {"done": n (complete)},
{"verifying": true}, {"verified": k}, {"ok": true}
or {"error": "..."}. Every large (LFS) file is checked against the SHA-256 Hugging Face publishes; pinned files
against our pinned SHA-256. A file that fails its check is deleted and the download reports an error.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def say(**msg: Any) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def written_since(roots: list[Path], t0: float) -> int:
    """Bytes in regular files changed since t0 under these folders (the repo folder and a shared blob store)."""
    total = 0
    for p in roots:
        for root, _d, files in os.walk(p):
            for f in files:
                with contextlib.suppress(OSError):
                    st = os.stat(os.path.join(root, f), follow_symlinks=False)
                    if st.st_mtime >= t0 and not os.path.islink(os.path.join(root, f)):
                        total += st.st_size
    return total


def fetch_hf(repo: str, file: str | None) -> None:
    from churchtranslate.models.location import use_project_model_cache  # noqa: PLC0415

    use_project_model_cache()
    from huggingface_hub import HfApi, constants, snapshot_download  # noqa: PLC0415

    info = HfApi().model_info(repo, files_metadata=True)
    sibs = [s for s in info.siblings or [] if file is None or s.rfilename == file]
    say(total=sum(s.size or 0 for s in sibs))
    cache = Path(constants.HF_HUB_CACHE)
    roots = [cache / ("models--" + repo.replace("/", "--")), cache / "blobs"]  # per-repo or shared blob store
    t0 = time.time() - 1
    stop = threading.Event()

    def progress() -> None:
        while not stop.wait(0.5):
            say(new=written_since(roots, t0))

    t = threading.Thread(target=progress, daemon=True)
    t.start()
    try:
        path = Path(snapshot_download(repo, revision=info.sha, allow_patterns=[file] if file else None))
    finally:
        stop.set()
        t.join()
    say(done=sum(s.size or 0 for s in sibs))  # complete
    say(verifying=True)
    checked = 0
    for s in sibs:
        if s.lfs is None:
            continue  # small text files (config, tokenizer): Hugging Face publishes no SHA-256 for them
        f = path / s.rfilename
        if not hmac.compare_digest(sha256(f), s.lfs.sha256):
            real = f.resolve()
            f.unlink(missing_ok=True)
            real.unlink(missing_ok=True)
            raise RuntimeError(f"{s.rfilename} failed its SHA-256 check and was deleted; download it again.")
        checked += 1
        say(verified=checked)
    if info.sha:  # snapshot_download(revision=<sha>) does not record "main"; loaders that ask for main need it
        ref = cache / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(info.sha)
    say(
        ok=True,
        method=f"SHA-256 of {checked} large files vs Hugging Face (revision {info.sha[:8] if info.sha else '?'})",
    )


def fetch_files(files: list[list[str]]) -> None:
    sizes = []
    for url, _dest, _sha in files:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            sizes.append(int(r.headers.get("Content-Length") or 0))
    say(total=sum(sizes))
    done_before = 0
    for (url, dest, expected), size in zip(files, sizes, strict=True):
        d = Path(dest)
        if d.exists() and hmac.compare_digest(sha256(d), expected):
            done_before += size
            say(done=done_before)
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        part = d.with_suffix(d.suffix + ".part")
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:
                have = 0  # server ignored the range: start again
            with part.open("ab" if have else "wb") as f:
                last = 0.0
                while block := r.read(1 << 20):
                    f.write(block)
                    have += len(block)
                    if time.time() - last > 0.5:
                        say(done=done_before + have)
                        last = time.time()
        say(verifying=True)
        if not hmac.compare_digest(sha256(part), expected):
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{d.name} failed its pinned SHA-256 check and was deleted.")
        part.replace(d)
        done_before += size
        say(done=done_before)
    say(verified=len(files))
    say(ok=True, method=f"pinned SHA-256 of {len(files)} files")


def main() -> None:
    src = json.loads(sys.argv[1])
    try:
        if src["type"] == "hf":
            fetch_hf(src["repo"], src.get("file"))
        elif src["type"] == "files":
            fetch_files(src["files"])
        else:
            raise ValueError(f"nothing to download for {src['type']}")
    except Exception as exc:  # noqa: BLE001 - reported to the manager
        say(error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
