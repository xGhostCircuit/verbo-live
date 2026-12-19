"""Cloudflare Tunnel for listeners outside the church (step 11, L5).

Runs `cloudflared` as a child process pointed ONLY at the listener port (never the operator port). Two modes:
- quick: free, no account, temporary https://<random>.trycloudflare.com address that changes on every start.
  Cloudflare: for testing; no uptime guarantee; max 200 in-flight requests (each listening phone holds one).
- named: the church's own Cloudflare account + domain. The tunnel token is kept in a 0600 file in the data
  folder, passed to cloudflared via the TUNNEL_TOKEN environment variable (not the command line), never returned
  by the API and never logged. The public hostname's service must be set to http://localhost:<listener port>.

The supervisor restarts cloudflared when it exits (backoff 2-60 s) and probes the public address so the operator
sees whether phones on the internet can actually reach the page.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from churchtranslate.paths import data_dir

log = logging.getLogger(__name__)
QUICK_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
PROBE_EVERY_S = 30.0


def find_cloudflared() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    from churchtranslate.install import resource  # noqa: PLC0415

    bundled = resource("bin", "cloudflared.exe" if sys.platform == "win32" else "cloudflared")
    if bundled is not None and bundled.is_file():  # an installed copy brings its own (step 18)
        return str(bundled)
    candidates = ["/opt/homebrew/bin/cloudflared", "/usr/local/bin/cloudflared"]
    if sys.platform == "win32":
        pf = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        candidates += [rf"{pf}\cloudflared\cloudflared.exe", r"C:\Program Files\cloudflared\cloudflared.exe"]
    return next((c for c in candidates if Path(c).is_file()), None)


def token_path() -> Path:
    return data_dir() / "cloudflare.token"


def save_token(token: str) -> None:
    p = token_path()
    p.write_text(token.strip())
    with contextlib.suppress(OSError):
        p.chmod(0o600)


def load_token() -> str | None:
    p = token_path()
    if not p.exists():
        _token_from_installer()
    return p.read_text().strip() or None if p.exists() else None


def _token_from_installer() -> None:
    """A private church edition's installer may carry that church's tunnel token (never the Free edition, never in
    git). It is copied once into this computer's private token file; if the operator later removes it, it is not
    copied again."""
    from churchtranslate.install import resource  # noqa: PLC0415

    bundled = resource("cloudflare.token")
    done = data_dir() / "cloudflare.token.installed"
    if bundled is None or not bundled.is_file() or done.exists():
        return
    token = bundled.read_text().strip()
    if token:
        save_token(token)
        done.write_text("copied once from the installer\n")


def clear_token() -> None:
    token_path().unlink(missing_ok=True)


class Tunnel:
    def __init__(self, on_change: Callable[[], None] = lambda: None, probe_secret: str = "") -> None:
        self.on_change, self.probe_secret = on_change, probe_secret
        # off | not_installed | starting | connected | unverified | unreachable | reconnecting | error
        self.state = "off"
        self.mode: str | None = None
        self.url: str | None = None
        self.previous_url: str | None = None  # quick mode: the address before the last restart
        self.url_changed_at: float | None = None
        self.error: str | None = None
        self.restarts = 0
        self.probe_ms: float | None = None
        self.log: deque[str] = deque(maxlen=40)
        self._key: tuple[Any, ...] | None = None
        self._task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None

    def status(self) -> dict[str, Any]:
        return {"state": self.state, "mode": self.mode, "url": self.url, "previous_url": self.previous_url,
                "url_changed_at": self.url_changed_at, "error": self.error, "restarts": self.restarts,
                "probe_ms": self.probe_ms, "installed": find_cloudflared() is not None,
                "has_token": load_token() is not None}  # fmt: skip

    def _set(self, **kw: Any) -> None:
        changed = any(getattr(self, k) != v for k, v in kw.items())
        for k, v in kw.items():
            setattr(self, k, v)
        if changed:
            self.on_change()

    async def apply(self, enabled: bool, mode: str, hostname: str, port: int) -> None:
        key = (enabled, mode, hostname, port, load_token() if mode == "named" else None)
        if key == self._key and (self._task or not enabled):
            return
        await self.stop()
        self._key = key
        if not enabled:
            return
        binary = find_cloudflared()
        if binary is None:
            self._set(state="not_installed", mode=mode,
                      error="cloudflared is not installed. Mac: brew install cloudflared. Windows: "
                            "winget install --id Cloudflare.cloudflared")  # fmt: skip
            return
        if mode == "named":
            token = load_token()
            if not token or not hostname:
                msg = "Named tunnel needs your tunnel token and public hostname (see the steps below)."
                self._set(state="error", mode=mode, url=None, error=msg)
                return
            cmd = [binary, "tunnel", "--no-autoupdate", "run"]
            env = {**os.environ, "TUNNEL_TOKEN": token}
            url: str | None = f"https://{hostname}/"
        else:
            cmd = [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
            env, url = dict(os.environ), None
        self._set(mode=mode, url=url, error=None, state="starting")
        self._task = asyncio.create_task(self._supervise(cmd, env), name="cloudflared")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        await self._kill()
        self._task, self._key = None, None
        if self.state != "off":
            self._set(state="off", error=None, probe_ms=None)

    async def _kill(self) -> None:
        p, self._proc = self._proc, None
        if p and p.returncode is None:
            p.terminate()
            try:
                await asyncio.wait_for(p.wait(), 5)
            except TimeoutError:
                p.kill()

    async def _supervise(self, cmd: list[str], env: dict[str, str]) -> None:
        delay = 2.0
        while True:
            started = time.monotonic()
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    # Windows: the app has no console, so cloudflared would open its own terminal window
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # fmt: skip
            except OSError as exc:
                self._set(state="error", error=f"Could not start cloudflared: {exc}")
                return
            probe = asyncio.create_task(self._probe_loop())
            try:
                await self._read(self._proc)
                await self._proc.wait()
            finally:
                probe.cancel()
            code = self._proc.returncode if self._proc else None
            self.restarts += 1
            if time.monotonic() - started > 120:
                delay = 2.0
            self._set(state="reconnecting", probe_ms=None,
                      error=f"cloudflared stopped (exit {code}); restarting in {delay:.0f} s. "
                            + (self.log[-1] if self.log else ""))  # fmt: skip
            await asyncio.sleep(delay)
            delay = min(60.0, delay * 2)

    async def _read(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        async for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            self.log.append(line[:300])
            m = QUICK_URL.search(line)
            if m and self.mode == "quick":
                new = m.group(0) + "/"
                if self.url and self.url != new:
                    self._set(previous_url=self.url, url_changed_at=time.time())
                self._set(url=new)
            if "Registered tunnel connection" in line:
                self._set(state="connected" if self.probe_ms is not None else "starting", error=None)
            elif " ERR " in line and ("Unauthorized" in line or "Invalid tunnel secret" in line):
                self._set(state="error", error="Cloudflare rejected the tunnel token. Paste it again.")

    async def _probe_loop(self) -> None:
        """Fetch the listener page's health check through Cloudflare, like a phone on the internet would."""
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            failures = 0
            while True:
                url = self.url
                if url:
                    t0 = time.perf_counter()
                    dns_problem = False
                    try:
                        r = await client.get(url + "healthz", params={"probe": self.probe_secret})
                        ok = r.status_code == 200 and r.json().get("ok") is True
                    except (httpx.HTTPError, ValueError) as exc:
                        ok = False
                        dns_problem = isinstance(exc.__context__ or exc.__cause__, socket.gaierror) or \
                            "nodename nor servname" in str(exc) or "Name or service not known" in str(exc)  # fmt: skip
                    if ok:
                        failures = 0
                        self._set(state="connected", error=None,
                                  probe_ms=round((time.perf_counter() - t0) * 1000))  # fmt: skip
                    else:
                        failures += 1
                        if dns_problem and failures >= 3 and self.state != "unverified":
                            # Cloudflare is fine; this network's DNS server still remembers "does not exist" for
                            # a newly created address (cleared within ~30 min). Phones elsewhere are unaffected.
                            self._set(state="unverified", probe_ms=None,
                                      error="This computer's network cannot look up the address yet (new DNS "
                                            "record still cached as missing). Phones on other networks can use "
                                            "it; check again in a few minutes.")  # fmt: skip
                        elif (
                            not dns_problem and failures >= 3 and self.state in ("connected", "starting", "unverified")
                        ):  # new quick DNS takes a moment
                            self._set(state="unreachable", probe_ms=None,
                                      error="The internet address does not answer. Check this computer's internet "
                                            "connection; local Wi-Fi listening keeps working.")  # fmt: skip
                await asyncio.sleep(PROBE_EVERY_S if failures == 0 and self.state == "connected" else 3.0)
