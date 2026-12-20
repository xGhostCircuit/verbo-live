"""Device watcher child process: sees plugged-in devices even while the app has an input open.

PortAudio only notices hot-plugged devices after it is re-initialised, which is impossible while a stream is open.
This process opens no streams, so it can re-initialise freely. It prints the input-device list as one JSON line
whenever it changes:  [["Core Audio", "XR18", 18], ...]
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import time


def snapshot() -> list[list]:
    import sounddevice as sd  # noqa: PLC0415

    sd._terminate()  # noqa: SLF001 - documented hot-plug workaround
    sd._initialize()  # noqa: SLF001
    apis = sd.query_hostapis()
    out = [[apis[d["hostapi"]]["name"], d["name"], d["max_input_channels"]] for d in sd.query_devices()
           if d["max_input_channels"] > 0]  # fmt: skip
    return sorted(out)


def main(interval_s: float = 2.0) -> None:
    last: list | None = None
    parent = os.getppid()
    while os.getppid() == parent:  # the app is gone (even after a crash): stop too
        try:
            now = snapshot()
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"watch: {exc}\n")
            now = last
        if now != last:
            sys.stdout.write(json.dumps(now) + "\n")
            sys.stdout.flush()
            last = now
        time.sleep(interval_s)


class InputWatch:
    """The app's side of the watcher process: is this input plugged in right now? Used while the backup microphone is
    in use (engine.py) to see the main input come back."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._now: set[tuple[str, str]] | None = None
        self._failed = False

    async def _read(self, stdout: asyncio.StreamReader) -> None:
        while line := await stdout.readline():
            with contextlib.suppress(ValueError):
                self._now = {(h, n) for h, n, _c in json.loads(line)}
        self._now, self._failed = None, True  # the process ended: cannot tell any more

    async def has(self, host_api: str, name: str) -> bool | None:
        """True / False, or None when it cannot be told (ASIO is never loaded in the watcher; or it did not start)."""
        if self._failed or host_api == "ASIO":
            return None
        if self._proc is None:
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "churchtranslate.audio.watch", "2",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    env={**os.environ, "CT_AUDIO_WATCHER": "1"},
                )  # fmt: skip
            except OSError:
                self._failed = True
                return None
            assert self._proc.stdout is not None
            self._reader = asyncio.create_task(self._read(self._proc.stdout), name="input-watch")
        return self._now is not None and (host_api, name) in self._now

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._proc.terminate()
            await self._proc.wait()


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
