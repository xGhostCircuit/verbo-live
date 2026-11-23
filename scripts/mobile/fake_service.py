"""TEST ONLY: a scripted listener service for trying the phone app (emulator or a real phone) without a sermon.

The real listener app and hub run; the "service" is a TEST FIXTURE: numbered test sentences and short beeps (a
different pitch each), never real speech or translation. Run from backend/:
    uv run python ../scripts/mobile/fake_service.py [--host 127.0.0.1] [--port 8899] [--every 3.0]
The Android emulator reaches this computer's 127.0.0.1 as http://10.0.2.2:<port>.
Prints one line per clip and how many audio bytes phones downloaded (proves a locked phone keeps playing).
"""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid

import numpy as np

from churchtranslate.listener.app import ListenerServer
from churchtranslate.listener.hub import MP3_RATE, ListenerHub, encode_mp3


def beep(n: int, seconds: float = 1.6) -> bytes:
    t = np.arange(int(MP3_RATE * seconds)) / MP3_RATE
    tone = 0.25 * np.sin(2 * np.pi * (330 + 40 * (n % 8)) * t) * np.minimum(1, np.minimum(t, seconds - t) * 20)
    return encode_mp3(tone.astype(np.float32), MP3_RATE)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--count", type=int, default=0, help="stop after N sentences (0 = run until Ctrl+C)")
    a = ap.parse_args()
    hub = ListenerHub()
    server = ListenerServer(hub, host=a.host)
    await server.start(a.port)
    print(f"TEST listener on http://{a.host}:{a.port}  ({server.state})", flush=True)
    await asyncio.sleep(2)
    hub.session_started(str(uuid.uuid4()), "TEST service (fixture)")
    n = 0
    while not a.count or n < a.count:
        n += 1
        tid = f"t{n}"
        hub._push("sentence", {"id": tid, "n": n, "spoken": None, "en": f"TEST sentence {n} (fixture).",
                               "ru": f"ТЕСТ: фраза {n} (проверка).", "refs": []})  # fmt: skip
        aid = f"{n}-{uuid.uuid4().hex[:8]}"
        hub.audio[aid] = beep(n)
        hub._push("speak", {"id": tid, "n": n, "text": f"TEST {n}", "audio": f"/audio/{aid}.mp3",
                            "duration_s": 1.6, "age_ms": 0})  # fmt: skip
        st = hub.stats()
        print(f"{time.strftime('%H:%M:%S')} sent TEST clip {n}  phones={st['local'] + st['remote']}  "
              f"downloaded={hub.served_bytes} bytes", flush=True)
        await asyncio.sleep(a.every)
    hub.session_ended()
    await asyncio.sleep(3)
    await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
