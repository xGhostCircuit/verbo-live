"""Internet connectivity monitor (P7: status display, loss warning, recovery).

Core interpretation never depends on the internet; this only informs the
operator (Cloudflare remote listeners, downloads and updates need it).
Each probe opens a TCP connection and closes it without sending any data.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ConnectivityStatus:
    state: str = "unknown"  # unknown | online | offline | disabled
    latency_ms: float | None = None
    last_online_at: float | None = None
    last_change_at: float | None = None
    target: str = ""
    consecutive_failures: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


async def probe(host: str, port: int, timeout_s: float) -> float | None:
    """Return TCP connect latency in ms, or None if unreachable."""
    t0 = time.perf_counter()
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout_s)
    except (OSError, TimeoutError):
        return None
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return round((time.perf_counter() - t0) * 1000, 1)


class ConnectivityMonitor:
    """Declares offline only after `failures_to_offline` consecutive failed probes
    across all targets, so one dropped packet does not alarm the operator."""

    def __init__(self, targets: list[tuple[str, int]], timeout_s: float = 3.0, failures_to_offline: int = 2) -> None:
        self.targets = targets
        self.timeout_s = timeout_s
        self.failures_to_offline = failures_to_offline
        self.status = ConnectivityStatus()

    async def check_once(self) -> tuple[ConnectivityStatus, bool]:
        """Probe targets in order; returns (status, changed)."""
        previous = self.status.state
        now = time.time()
        for host, port in self.targets:
            ms = await probe(host, port, self.timeout_s)
            if ms is not None:
                self.status.state = "online"
                self.status.latency_ms = ms
                self.status.last_online_at = now
                self.status.target = f"{host}:{port}"
                self.status.consecutive_failures = 0
                break
        else:
            self.status.consecutive_failures += 1
            self.status.latency_ms = None
            if self.status.consecutive_failures >= self.failures_to_offline or previous == "unknown":
                self.status.state = "offline"
        changed = self.status.state != previous
        if changed:
            self.status.last_change_at = now
        return self.status, changed

    def disable(self) -> None:
        self.status = ConnectivityStatus(state="disabled")
