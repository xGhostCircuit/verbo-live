"""In-app updates (owner 2026-11-20): every edition shows its version, "Update available vX.Y.Z" and an Update button.

How it works:
- Each edition has its own channel ("free", or a church edition's update_channel id), so a church can be held
  back. A channel's manifest latest-<channel>.json (+ .sig) is published on the public GitHub project; it
  holds no secrets — church keys, tunnel token and Bible are already on the church computer from the first install.
- The manifest is signed with the owner's Ed25519 key (only on the owner's Mac); this app carries the public key and
  refuses anything not signed, for another channel, not newer, or whose package does not match its SHA-256.
- An update is the app's code only (backend + operator screens, a few MB). It is unpacked into the data folder
  (app/versions/<v>/) — the installed app, the AI models, settings and keys are never touched — and app/current.json
  points at it. ct_boot.py starts it on the next start; if it does not start well, it rolls back by itself.
- Never while a service runs: download/install/restart are refused during a session (the check itself is allowed).
- If a new version needs new Python parts (different runtime), the update says so and links the full installer.
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from churchtranslate._version import __version__
from churchtranslate.install import code_dir, edition, resource
from churchtranslate.paths import data_dir

log = logging.getLogger(__name__)

# The public GitHub project's "latest release" files (set when the owner creates the project; empty = not set up).
FEED = "https://github.com/xGhostCircuit/verbo-live/releases/latest/download"
# Owner's update signing public keys (raw Ed25519, base64): main + spare. Written by scripts/release/keygen.py.
PUBLIC_KEYS: list[str] = [
    "aBE6cMZudb5j52LnQiehUAHn9k2S5CRYBTGrE3zYeP4=",
    "WOBTeddVsvpRVmL22sTelz2fni/OTXfWHQNn9SeN9bc=",
]

MAX_MANIFEST = 64 * 1024
MAX_PACKAGE = 300 * 1024 * 1024
CHECK_EVERY_S = 24 * 3600
FIRST_CHECK_S = 30
CONFIRM_AFTER_S = 30
TOP_LEVEL = {"backend", "web"}

RESTART = threading.Event()  # set by "Restart now"; the launcher starts the app again (exit code 75 on the Mac)
RESTART_EXIT_CODE = 75
_on_restart: list[Callable[[], None]] = []


class UpdateError(Exception):
    pass


def version_tuple(v: Any) -> tuple[int, ...]:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else ()


def channel() -> str | None:
    """The update channel's public name. Church editions carry a meaningless "update_channel" id (2026-12-07: the
    feed is public, so a church's name must not appear in its file names); older installers use the edition name."""
    e = edition()
    c = (e.get("update_channel") or e.get("edition")) if e else None
    return c if isinstance(c, str) and re.fullmatch(r"[a-z0-9-]{1,64}", c) else None


def edition_name() -> str | None:
    """Shown in Settings: the church's name from this installer's edition.json, "Free edition", or None (developer)."""
    e = edition()
    if not e:
        return None
    name = e.get("church_name")
    return name if isinstance(name, str) and name else "Free edition"


def runtime_id() -> str | None:
    f = resource("runtime_id")
    with contextlib.suppress(OSError):
        if f is not None and f.is_file():
            return f.read_text("utf-8").strip() or None
    return None


def os_key() -> str:
    return "windows" if sys.platform == "win32" else "mac"


def feed() -> str:
    return os.environ.get("CT_UPDATE_FEED", FEED).rstrip("/")


def public_keys() -> list[str]:
    extra = os.environ.get("CT_UPDATE_TEST_KEY")  # tests only
    return [*PUBLIC_KEYS, extra] if extra else list(PUBLIC_KEYS)


def app_dir() -> Path:
    p = data_dir() / "app"
    p.mkdir(parents=True, exist_ok=True)
    return p


def updates_dir() -> Path:
    p = data_dir() / "updates"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_json(p: Path) -> dict[str, Any]:
    try:
        d = json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _write_json(p: Path, d: dict[str, Any]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), "utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------- verification
def verify_manifest(raw: bytes, sig_b64: str, my_channel: str, running: str, last_published: str | None) -> dict:
    """The manifest, only if it is signed by the owner, for this channel and newer than what runs now."""
    from cryptography.exceptions import InvalidSignature  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # noqa: PLC0415

    if len(raw) > MAX_MANIFEST:
        raise UpdateError("The update information is too large.")
    try:
        sig = base64.b64decode(sig_b64.strip(), validate=True)
    except ValueError:
        raise UpdateError("The update signature is unreadable.") from None
    for k in public_keys():
        try:
            Ed25519PublicKey.from_public_bytes(base64.b64decode(k)).verify(sig, raw)
            break
        except (InvalidSignature, ValueError):
            continue
    else:
        raise UpdateError("The update is not signed by Verbo Live: refused.")
    try:
        m = json.loads(raw)
    except ValueError:
        raise UpdateError("The update information is unreadable.") from None
    if not isinstance(m, dict) or m.get("format") != 1:
        raise UpdateError("This update needs a newer Verbo Live: download the new installer.")
    if m.get("channel") != my_channel:
        raise UpdateError("This update is for another edition: refused.")
    if not version_tuple(m.get("version")):
        raise UpdateError("The update has no valid version number.")
    if last_published and str(m.get("published", "")) < last_published:
        raise UpdateError("This update information is older than one already seen: refused.")
    app = m.get("app")
    if not isinstance(app, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(app.get("sha256", ""))):
        raise UpdateError("The update package is not described correctly.")
    if not isinstance(app.get("size"), int) or not 0 < app["size"] <= MAX_PACKAGE:
        raise UpdateError("The update package size is not allowed.")
    url = str(app.get("url", ""))
    if not (url.startswith("https://") or (os.environ.get("CT_UPDATE_FEED") and url.startswith("http://127.0.0.1"))):
        raise UpdateError("The update must come over a secure connection.")
    m["newer"] = version_tuple(m["version"]) > version_tuple(running)
    return m


def safe_extract(package: Path, dest: Path, version: str) -> None:
    """Unpack only backend/ and web/, never outside dest, no links; the package must be the version it says."""
    with zipfile.ZipFile(package) as z:
        for info in z.infolist():
            name = info.filename
            parts = Path(name).parts
            mode = info.external_attr >> 16
            if (name.startswith(("/", "\\")) or ".." in parts or ":" in name or "\\" in name or not parts
                    or parts[0] not in TOP_LEVEL or stat.S_ISLNK(mode)):  # fmt: skip
                raise UpdateError(f"The update package contains an unsafe file: {name[:80]}")
        z.extractall(dest)
    ver = dest / "backend" / "churchtranslate" / "_version.py"
    found = re.search(r'__version__\s*=\s*"([^"]+)"', ver.read_text("utf-8")) if ver.is_file() else None
    if not found or found.group(1) != version or not (dest / "web" / "index.html").is_file():
        raise UpdateError("The update package does not match its version.")


def backup_data(version: str) -> Path:
    """Settings and databases are copied before a new version first starts (it can always go back)."""
    dest = data_dir() / "backups" / f"before-{version}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in data_dir().iterdir():
        if not f.is_file():
            continue
        if f.suffix in (".db", ".sqlite", ".sqlite3"):
            src = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            try:
                out = sqlite3.connect(dest / f.name)
                with out:
                    src.backup(out)
                out.close()
            finally:
                src.close()
        elif f.suffix == ".json":
            shutil.copy2(f, dest / f.name)
    return dest


# ------------------------------------------------------------------------------------------------- the updater
class Updater:
    def __init__(self, is_busy: Callable[[], str | None] = lambda: None) -> None:
        self.is_busy = is_busy
        self.phase = "idle"  # idle | checking | downloading | installing | ready | error
        self.progress = 0.0
        self.error: str | None = None
        self.state_file = updates_dir() / "state.json"
        self.state = _read_json(self.state_file)
        self.state.setdefault("auto_check", True)
        self._lock = threading.Lock()

    # ---- facts
    def running_from_update(self) -> bool:
        return code_dir() is not None

    def current(self) -> dict[str, Any]:
        return _read_json(app_dir() / "current.json")

    def status(self) -> dict[str, Any]:
        ch, cur = channel(), self.current()
        avail = self.state.get("available")
        if avail and version_tuple(avail.get("version")) <= version_tuple(__version__):
            avail = None
        busy = self.is_busy()
        if ch is None:
            off = "This is a developer copy: updates are off."
        elif not feed() or not public_keys():
            off = "Updates are not set up yet in this version."
        else:
            off = None
        return {
            "version": __version__, "channel": ch, "edition_name": edition_name(),
            "from_update": self.running_from_update(),
            "previous": cur.get("previous") if self.running_from_update() else None,
            "can_go_back": self.running_from_update(),
            "rolled_back": cur.get("rolled_back"),
            "available": avail, "last_checked": self.state.get("last_checked"),
            "auto_check": bool(self.state.get("auto_check", True)),
            "phase": self.phase, "progress": round(self.progress, 3), "error": self.error,
            "busy": busy, "off": off,
        }  # fmt: skip

    def set_auto(self, on: bool) -> None:
        self.state["auto_check"] = bool(on)
        _write_json(self.state_file, self.state)

    # ---- check
    def _get(self, url: str, limit: int) -> bytes:
        import httpx  # noqa: PLC0415

        with httpx.Client(timeout=20, follow_redirects=True) as c, c.stream("GET", url) as r:
            r.raise_for_status()
            out = bytearray()
            for chunk in r.iter_bytes():
                out += chunk
                if len(out) > limit:
                    raise UpdateError("The update information is too large.")
            return bytes(out)

    def check(self) -> dict[str, Any]:
        ch = channel()
        if ch is None or not feed() or not public_keys():
            return self.status()
        with self._lock:
            self.phase, self.error = "checking", None
        try:
            raw = self._get(f"{feed()}/latest-{ch}.json", MAX_MANIFEST)
            sig = self._get(f"{feed()}/latest-{ch}.json.sig", 1024).decode("ascii", "replace")
            m = verify_manifest(raw, sig, ch, __version__, self.state.get("last_published"))
            self.state["last_published"] = m.get("published")
            rt = m["app"].get("runtime")  # {"mac": id, "windows": id}: the Python parts the new code needs
            want = rt.get(os_key()) if isinstance(rt, dict) else None
            needs_installer = bool(m["newer"]) and want is not None and want != runtime_id()
            self.state["available"] = {
                "version": m["version"], "notes": str(m.get("notes", ""))[:4000],
                "notes_ru": str(m.get("notes_ru", ""))[:4000], "published": m.get("published"),
                "needs_installer": needs_installer, "installer": m.get("installer") or {},
                "expired": str(m.get("expires", "9999")) < dt.datetime.now(dt.UTC).isoformat(),
                "app": m["app"],
            } if m["newer"] else None  # fmt: skip
            self.phase = "idle"
        except UpdateError as exc:
            self.phase, self.error = "error", str(exc)
        except Exception as exc:  # noqa: BLE001 - offline / GitHub down: say so quietly, try again later
            log.info("update check failed: %s", exc)
            self.phase, self.error = "error", "Could not reach the update server (no internet?)."
        self.state["last_checked"] = time.time()
        _write_json(self.state_file, self.state)
        return self.status()

    # ---- download + install (beside the running version)
    def install(self) -> dict[str, Any]:
        busy = self.is_busy()
        if busy:
            raise UpdateError(busy)
        avail = self.state.get("available")
        if not avail:
            raise UpdateError("No update is available.")
        if avail.get("needs_installer"):
            raise UpdateError("This update needs the new full installer (new Python parts).")
        if not self._lock.acquire(blocking=False):
            raise UpdateError("An update is already in progress.")
        try:
            return self._install(avail)
        finally:
            self._lock.release()

    def _install(self, avail: dict[str, Any]) -> dict[str, Any]:
        import httpx  # noqa: PLC0415

        v, app = str(avail["version"]), avail["app"]
        staging = updates_dir() / "staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        pkg = staging / f"verbo-app-{v}.zip"
        self.phase, self.progress, self.error = "downloading", 0.0, None
        try:
            h, n = hashlib.sha256(), 0
            with httpx.Client(timeout=60, follow_redirects=True) as c, c.stream("GET", app["url"]) as r, \
                    pkg.open("wb") as f:  # fmt: skip
                r.raise_for_status()
                for chunk in r.iter_bytes(1 << 16):
                    n += len(chunk)
                    if n > app["size"]:
                        raise UpdateError("The update package is larger than announced: refused.")
                    h.update(chunk)
                    f.write(chunk)
                    self.progress = n / app["size"]
                    busy = self.is_busy()
                    if busy:
                        raise UpdateError(busy)
            if n != app["size"] or h.hexdigest() != app["sha256"]:
                raise UpdateError("The downloaded update is damaged (check failed): nothing was changed.")
            self.phase = "installing"
            versions = app_dir() / "versions"
            versions.mkdir(exist_ok=True)
            part, final = versions / f"{v}.partial", versions / v
            shutil.rmtree(part, ignore_errors=True)
            safe_extract(pkg, part, v)
            shutil.rmtree(final, ignore_errors=True)
            os.replace(part, final)
            (final / ".ok").write_text("verified\n")
            backup_data(v)
            cur = self.current()
            bad = [b for b in cur.get("bad", []) if b != v]
            prev = __version__ if self.running_from_update() else None
            _write_json(app_dir() / "current.json",
                        {"version": v, "previous": prev, "pending": True, "attempts": 0, "bad": bad})  # fmt: skip
            self.phase, self.progress = "ready", 1.0
            log.info("update %s installed beside %s; starts on the next start", v, __version__)
        except UpdateError as exc:
            self.phase, self.error = "error", str(exc)
            raise
        except Exception as exc:
            self.phase, self.error = "error", f"The update could not be installed: {exc}"[:300]
            raise UpdateError(self.error) from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return self.status()

    # ---- after a start, go back, restart
    def confirm_started(self) -> None:
        """Called once the app has run well for a while: the new version stays (no automatic roll-back)."""
        cur = self.current()
        if self.running_from_update() and cur.get("version") == __version__ and cur.get("pending"):
            cur.update(pending=False, attempts=0)
            _write_json(app_dir() / "current.json", cur)

    def go_back(self) -> dict[str, Any]:
        busy = self.is_busy()
        if busy:
            raise UpdateError(busy)
        if not self.running_from_update():
            raise UpdateError("This is the installed version: there is nothing to go back to.")
        cur = self.current()
        bad = [*cur.get("bad", []), __version__]
        _write_json(app_dir() / "current.json", {"version": cur.get("previous"), "previous": None, "pending": False,
                                                 "attempts": 0, "bad": bad})  # fmt: skip
        self.phase = "ready"
        return self.status()

    def restart(self) -> None:
        busy = self.is_busy()
        if busy:
            raise UpdateError(busy)
        RESTART.set()
        for fn in _on_restart:
            fn()

    def cleanup(self) -> None:
        """Remove half-finished downloads and versions that are neither running nor the one to go back to."""
        shutil.rmtree(updates_dir() / "staging", ignore_errors=True)
        cur = self.current()
        keep = {cur.get("version"), cur.get("previous"), __version__}
        versions = app_dir() / "versions"
        if versions.is_dir():
            for d in versions.iterdir():
                if d.is_dir() and d.name not in keep:
                    shutil.rmtree(d, ignore_errors=True)


def on_restart(fn: Callable[[], None]) -> None:
    _on_restart.append(fn)
