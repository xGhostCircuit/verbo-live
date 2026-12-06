"""Second live recorder (learning): input quality, OpenAI stream gaps/delay, transcript, listeners, computer load.

Writes into OUT:
  dynamics.csv     - every 1 s: level, 8 s loudness range (speech has 20-45 dB, music/hum 3-8 dB), clipping
  transcript.txt   - readable: what OpenAI heard (RU) and said (EN), per ~sentence, with times
  stream.csv       - per OpenAI event: wall time, kind, seconds since previous of that kind
  system.csv       - every 15 s: CPU load, memory pressure, default output device, app/translator memory
  alerts2.log      - problems (also stdout)
Read-only towards the app.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"
GAIN = 10 ** (float(os.environ.get("WATCH_GAIN_DB", "0")) / 20)  # same boost as the app gives this input
OUT = Path(sys.argv[1])
alerts = open(OUT / "alerts2.log", "a", buffering=1)
room = {"range": 99.0, "db": -120.0}


def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def alert(msg: str) -> None:
    line = f"{now()} {msg}"
    alerts.write(line + "\n")
    print(line, flush=True)


def dynamics() -> None:
    idx = next(i for i, d in enumerate(sd.query_devices()) if os.environ.get("WATCH_DEVICE", "Scarlett") in d["name"] and d["max_input_channels"] > 0)
    ch = sd.query_devices(idx)["max_input_channels"]
    lv: deque[float] = deque(maxlen=80)  # 8 s of 100 ms
    out = open(OUT / "dynamics.csv", "a", buffering=1)
    wall = False
    wall_since = None
    clip_n = 0
    last_clip_alert = 0.0
    n = 0
    with sd.InputStream(device=idx, channels=ch, samplerate=48000, dtype="float32", blocksize=4800) as s:
        while True:
            x, _ = s.read(4800)
            m = x[:, 0] * GAIN
            r = float(np.sqrt((m**2).mean()))
            lv.append(20 * np.log10(r + 1e-9))
            clip_n += int((np.abs(m) > 0.98).sum())
            n += 1
            if n % 10 or len(lv) < 40:
                continue
            a = np.array(lv)
            p95, p10 = float(np.percentile(a, 95)), float(np.percentile(a, 10))
            rng = p95 - p10
            room.update(range=rng, db=p95)
            out.write(f"{time.time():.1f},{p95:.1f},{p10:.1f},{rng:.1f},{clip_n}\n")
            if clip_n > 20 and time.time() - last_clip_alert > 60:
                alert(f"INPUT CLIPPING ({clip_n} samples at 100% in 1 s) - turn Scarlett gain down")
                last_clip_alert = time.time()
            clip_n = 0
            is_wall = p95 > -35 and rng < 8
            if is_wall:
                wall_since = wall_since or time.time()
                if not wall and time.time() - wall_since > 15:
                    wall = True
                    alert(f"INPUT = STEADY WALL OF SOUND (loud {p95:.0f} dB, range only {rng:.0f} dB) - music/hum, voice buried")
            else:
                wall_since = None
                if wall and rng > 15:
                    wall = False
                    alert(f"input back to speech-like ({rng:.0f} dB range)")


def stream() -> None:
    logs = APP / "paid_logs"
    cur, fh = None, None
    csv = open(OUT / "stream.csv", "a", buffering=1)
    tr = open(OUT / "transcript.txt", "a", buffering=1)
    last = {}
    heard, said = "", ""
    gap_warned = False
    t_said = time.time()
    while True:
        newest = max((p for p in logs.glob("ses_*.jsonl") if not p.name.endswith("-cloud.jsonl")),
                     key=lambda p: p.stat().st_mtime, default=None)  # fmt: skip
        if newest and newest != cur and time.time() - newest.stat().st_mtime < 30:
            cur, fh = newest, open(newest)
            fh.seek(0, 2) if newest.stat().st_size > 50_000 else None
            tr.write(f"\n===== {now()} {newest.stem} =====\n")
            alert(f"following OpenAI stream {newest.stem}")
            heard = said = ""
        line = fh.readline() if fh else ""
        if not line:
            if fh and room["db"] > -35 and room["range"] > 12 and time.time() - t_said > 12 and not gap_warned:
                alert(f"VOICE GAP {time.time() - t_said:.0f}s while room sounds like speech (range {room['range']:.0f} dB)")
                gap_warned = True
            time.sleep(0.3)
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        k = e.get("kind")
        dt = e["t"] - last.get(k, e["t"])
        last[k] = e["t"]
        csv.write(f"{e['t']:.2f},{k},{dt:.2f},{room['db']:.0f},{room['range']:.0f}\n")
        if k == "heard":
            heard += e.get("delta", "")
        elif k == "text":
            t_said, gap_warned = time.time(), False
            said += e.get("delta", "")
            if re.search(r"[.!?…]\s*$", said):
                tr.write(f"{now()} RU: {heard.strip()}\n{now()} EN: {said.strip()}\n\n")
                heard = said = ""
        else:
            alert(f"OpenAI {k}: {json.dumps({a: b for a, b in e.items() if a not in ('t', 'kind')}, ensure_ascii=False)[:200]}")


def system() -> None:
    out = open(OUT / "system.csv", "a", buffering=1)
    prev_dev = None
    while True:
        try:
            load = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.strip()
            mp = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
            free = re.search(r"(\d+)%", mp)
            sp = subprocess.run(["system_profiler", "SPAudioDataType"], capture_output=True, text=True).stdout
            dev = None
            for blk in sp.split("\n\n"):
                if "Default Output Device: Yes" in blk:
                    pass
            m = re.findall(r"\n\s{8}(\S[^\n]*):\n((?:\s{10}[^\n]*\n)+)", sp)
            for name, body in m:
                if "Default Output Device: Yes" in body:
                    dev = name + (" (Bluetooth)" if "Bluetooth" in body else "")
            ps = subprocess.run(["ps", "-axo", "rss,command"], capture_output=True, text=True).stdout
            app = sum(int(l.split()[0]) for l in ps.splitlines()[1:] if "churchtranslate serve" in l) // 1024
            out.write(f"{time.time():.0f},{load},{free.group(1) if free else ''},{dev},{app}\n")
            if dev != prev_dev:
                if prev_dev is not None:
                    alert(f"COMPUTER OUTPUT changed: {prev_dev} -> {dev}")
                prev_dev = dev
            l1 = float(load.strip("{} ").split()[0])
            if l1 > 14:
                alert(f"COMPUTER BUSY: load {l1:.1f}")
        except Exception as e:  # noqa: BLE001
            alert(f"system probe error {e!r}")
        time.sleep(15)


def listeners() -> None:
    log = APP / "logs/churchtranslate.log"
    f = open(log)
    f.seek(0, 2)
    n = 0
    while True:
        line = f.readline()
        if not line:
            time.sleep(0.5)
            if f.tell() > log.stat().st_size:  # rotated
                f = open(log)
            continue
        m = re.search(r"(\d+\.\d+\.\d+\.\d+):\d+ - \"WebSocket", line)
        if m and not m.group(1).startswith("127."):
            n += 1
            alert(f"phone/listener connected from {m.group(1)} (#{n} this run)")
        if "Voice output ran short" in line:
            alert("VOICE CRACKLE: " + line.split(": ", 1)[-1].strip())


for fn in (dynamics, stream, system, listeners):
    threading.Thread(target=fn, daemon=True, name=fn.__name__).start()
alert(f"learning recorder started -> {OUT}")
while True:
    time.sleep(60)
    dead = [t.name for t in threading.enumerate() if t.name in ("dynamics", "stream", "system", "listeners")]
    if len(dead) < 4:
        alert(f"RECORDER2 thread died; alive: {dead}")
