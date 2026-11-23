"""Device watcher child process: sees plugged-in devices even while the app has an input open.

PortAudio only notices hot-plugged devices after it is re-initialised, which is impossible while a stream is open.
This process opens no streams, so it can re-initialise freely. It prints the input-device list as one JSON line
whenever it changes:  [["Core Audio", "XR18", 18], ...]
"""

from __future__ import annotations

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


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
