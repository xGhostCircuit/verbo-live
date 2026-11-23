"""Verbo Live start-up (installed copies): picks WHICH version of the app's code runs, then starts it.

Updates (churchtranslate/update) never write into the installed app. They unpack each new version into the data
folder (app/versions/<version>/ with backend/ and web/) and point app/current.json at it. This file stays in the
installed app and is never updated, so it is kept small and only uses the standard library.

Rules:
- the installed copy runs unless current.json names a verified (.ok) version NEWER than the installed one
  (installing a newer full installer always wins over an older update);
- a new version is "pending" until the running app confirms it started well; if it fails to confirm twice, it is
  marked bad and the previous version (or the installed copy) runs instead — a broken update rolls itself back.

Mac: the desktop shell runs `python ct_boot.py serve ...`. Windows: "ChurchTranslate Pro.pyw" calls prepare().
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import runpy
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent  # the installed backend/ folder
MAX_ATTEMPTS = 2


def data_dir() -> Path:  # same rules as churchtranslate.paths.data_dir (kept here: this file imports nothing)
    override = os.environ.get("CT_DATA_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ChurchTranslate Pro"
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "ChurchTranslate Pro"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "churchtranslate-pro"


def version_tuple(v: str | None) -> tuple[int, ...]:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", (v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else ()


def installed_version(base: Path = BASE) -> str:
    try:
        text = (base / "churchtranslate" / "_version.py").read_text("utf-8")
    except OSError:
        return "0.0.0"
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


def _write(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), "utf-8")
    os.replace(tmp, path)  # atomic: a power cut never leaves half a file


def choose(data: Path | None = None, base: Path = BASE) -> Path | None:
    """The folder of the version to run (it holds backend/ and web/), or None for the installed copy."""
    app = (data or data_dir()) / "app"
    current = app / "current.json"
    try:
        state = json.loads(current.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    floor = version_tuple(installed_version(base))
    bad = [b for b in state.get("bad", []) if isinstance(b, str)]
    for _ in range(4):  # current, then previous, then the installed copy
        v = state.get("version")
        folder = app / "versions" / str(v)
        usable = (isinstance(v, str) and version_tuple(v) > floor and v not in bad and (folder / ".ok").is_file()
                  and (folder / "backend" / "churchtranslate").is_dir())  # fmt: skip
        if usable and state.get("pending"):
            state["attempts"] = int(state.get("attempts", 0)) + 1
            if state["attempts"] > MAX_ATTEMPTS:  # it never confirmed a good start: roll back
                bad.append(str(v))
                state.update(bad=bad, rolled_back=v, pending=False, attempts=0,
                             version=state.get("previous"), previous=None)  # fmt: skip
                continue
        if usable:
            with contextlib.suppress(OSError):
                _write(current, state)
            return folder
        if not v:
            break
        state.update(version=state.get("previous"), previous=None, pending=False, attempts=0)
    with contextlib.suppress(OSError):
        state.update(version=None, pending=False, attempts=0, bad=bad)
        _write(current, state)
    return None


def prepare() -> Path:
    """Put the chosen version's code first on the import path; returns its backend/ folder."""
    folder = choose()
    if folder is None:
        backend = BASE
    else:
        backend = folder / "backend"
        os.environ["CT_CODE_DIR"] = str(folder)
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    return backend


if __name__ == "__main__":
    if str(BASE) in sys.path:  # `python ct_boot.py` put the installed code first: the chosen version decides
        sys.path.remove(str(BASE))
    prepare()
    sys.argv = ["churchtranslate", *sys.argv[1:]]
    runpy.run_module("churchtranslate", run_name="__main__", alter_sys=True)
