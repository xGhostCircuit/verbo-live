"""Memory and process monitoring during a service (step 17, RL1).

Every minute: one log line with the memory of the app and each of its helper processes (translation model, tunnel)
and the computer's free memory, so a problem after a service can be traced in the log file. The operator is warned
(once per 10 minutes) when the computer is running out of memory, or when the app itself keeps growing.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

log = logging.getLogger(__name__)

LOW_FREE_FRACTION = 0.08  # below 8 % free (or under 1.5 GB), macOS/Windows start swapping: speech falls behind
LOW_FREE_BYTES = 1.5 * 2**30
GROWTH_WARN_MB = 1500  # the app itself grew this much since it warmed up: a leak, restart after the service
WARMUP_S = 600.0
REPEAT_S = 600.0


def _label(p: psutil.Process) -> str:
    with contextlib.suppress(psutil.Error):
        cmd = " ".join(p.cmdline())
        if "mlx_worker" in cmd or "llama-server" in cmd:
            return "translator"
        if "cloudflared" in cmd:
            return "tunnel"
        if "audio.watch" in cmd:
            return "audio-watch"
        if "models.fetch" in cmd:
            return "download"
        return p.name()
    return "?"


@dataclass
class ResourceMonitor:
    warn: Any = None  # callable(message) -> None: shown to the operator
    started: float = field(default_factory=time.monotonic)
    baseline_mb: float | None = None
    last_warned: dict[str, float] = field(default_factory=dict)
    last: dict[str, Any] = field(default_factory=dict)

    def sample(self) -> dict[str, Any]:
        me = psutil.Process(os.getpid())
        procs: dict[str, float] = {"app": me.memory_info().rss / 2**20}
        for ch in me.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                k = _label(ch)
                procs[k] = procs.get(k, 0.0) + ch.memory_info().rss / 2**20
        vm = psutil.virtual_memory()
        self.last = {"processes_mb": {k: round(v) for k, v in procs.items()},
                     "free_gb": round(vm.available / 2**30, 1), "free_pct": round(100 * vm.available / vm.total, 1),
                     "total_gb": round(vm.total / 2**30)}  # fmt: skip
        return self.last

    def check(self) -> list[str]:
        s = self.sample()
        procs = ", ".join(f"{k} {v} MB" for k, v in s["processes_mb"].items())
        log.info("resources: %s · computer free %.1f GB (%.0f%%)", procs, s["free_gb"], s["free_pct"])
        warnings = []
        free = s["free_gb"] * 2**30
        if s["free_pct"] / 100 < LOW_FREE_FRACTION or free < LOW_FREE_BYTES:
            warnings.append(("low_memory", f"This computer is almost out of memory ({s['free_gb']} GB free). Close "
                                           "other programs; speech may fall behind."))  # fmt: skip
        app = s["processes_mb"]["app"]
        if time.monotonic() - self.started >= WARMUP_S:
            if self.baseline_mb is None:
                self.baseline_mb = app
            elif app - self.baseline_mb > GROWTH_WARN_MB:
                warnings.append(("growth", f"ChurchTranslate has grown by {app - self.baseline_mb:.0f} MB during this "
                                           "run. It keeps working; restart it after the service."))  # fmt: skip
        shown = []
        now = time.monotonic()
        for key, msg in warnings:
            if now - self.last_warned.get(key, -1e9) >= REPEAT_S:
                self.last_warned[key] = now
                log.warning(msg)
                if self.warn:
                    self.warn(msg)
                shown.append(msg)
        return shown
