"""Live-service recorder: keeps everything needed to analyse a real service afterwards.

Writes into OUT (default data/eval/live_<date>/):
  status.jsonl   - /api/session snapshot every 5 s
  levels.csv     - input level per channel every 2 s (Scarlett / chosen device)
  audio_NNN.flac - the room input (channel 1), 16 kHz mono, 10-minute files
  alerts.log     - problems detected (also printed to stdout for live monitoring)
Read-only towards the app: it only GETs /api/session and opens the input device in shared mode.
"""

import json
import os
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from churchtranslate.audio.boost import InputBoost  # the app's own boost (backs off when loud)

APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"
GAIN = 10 ** (float(os.environ.get("WATCH_GAIN_DB", "0")) / 20)  # same boost as the app gives this input
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = os.environ.get("WATCH_DEVICE", "Scarlett")
TOKEN = (APP / "operator.token").read_text().strip()
alerts = open(OUT / "alerts.log", "a", buffering=1)
last_level = {"db": -120.0, "t": 0.0}


def alert(msg: str) -> None:
    line = f"{datetime.now():%H:%M:%S} {msg}"
    alerts.write(line + "\n")
    print(line, flush=True)


def audio() -> None:
    idx = next(i for i, d in enumerate(sd.query_devices()) if DEVICE in d["name"] and d["max_input_channels"] > 0)
    ch = sd.query_devices(idx)["max_input_channels"]
    sr = 48000
    levels = open(OUT / "levels.csv", "a", buffering=1)
    part, f, started, acc = 0, None, 0.0, []

    def open_part():
        nonlocal part, f, started
        while (OUT / f"audio_{part:03d}.flac").exists():
            part += 1
        f = sf.SoundFile(OUT / f"audio_{part:03d}.flac", "w", 16000, 1, format="FLAC", subtype="PCM_24")
        started = time.time()

    BOOST = InputBoost(sr); BOOST_DB = float(os.environ.get("WATCH_GAIN_DB", "0"))
    open_part()
    with sd.InputStream(device=idx, channels=ch, samplerate=sr, dtype="float32", blocksize=4800) as s:
        while True:
            x, _ = s.read(4800)
            x = BOOST.process(x, BOOST_DB)
            mono = x[:, 0]
            f.write(mono[::3])  # 48k -> 16k (speech band; fine for review + re-transcription)
            acc.append(x)
            if sum(len(a) for a in acc) >= sr * 2:
                blk = np.concatenate(acc)
                acc = []
                dbs = [20 * np.log10(np.sqrt((blk[:, c] ** 2).mean()) + 1e-9) for c in range(ch)]
                levels.write(f"{time.time():.1f}," + ",".join(f"{d:.1f}" for d in dbs) + "\n")
                last_level.update(db=float(dbs[0]), t=time.time())
            if time.time() - started > 600:
                f.close()
                part += 1
                open_part()


def status() -> None:
    st = open(OUT / "status.jsonl", "a", buffering=1)
    prev: dict = {}
    last_spoken_change = time.time()
    loud_since = None
    fails = 0
    while True:
        try:
            req = urllib.request.Request("http://127.0.0.1:8765/api/session", headers={"x-operator-token": TOKEN})
            s = json.load(urllib.request.urlopen(req, timeout=4))
            fails = 0
        except Exception as e:  # noqa: BLE001
            fails += 1
            if fails in (2, 12):
                alert(f"APP NOT ANSWERING ({e})")
            time.sleep(5)
            continue
        s["_t"] = time.time()
        s["_level_db"] = round(float(last_level["db"]), 1)
        st.write(json.dumps(s, ensure_ascii=False, default=float) + "\n")
        ses, paid, sp, tr = s.get("session"), s.get("paid") or {}, s.get("speech") or {}, s.get("translation") or {}
        sid = ses and ses.get("session_id")
        if sid != prev.get("sid"):
            alert(f"SESSION {'STARTED ' + sid if sid else 'ENDED / none running'}")
        if paid.get("state") != prev.get("pstate") and prev:
            alert(f"PAID AI state {prev.get('pstate')} -> {paid.get('state')} err={paid.get('error')} note={paid.get('note')}")
        if paid.get("speaking") != prev.get("speaking") and prev:
            alert(f"VOICE now from {paid.get('speaking')} (was {prev.get('speaking')})")
        if paid.get("reconnects", 0) > prev.get("reconn", 0):
            alert(f"PAID AI reconnect #{paid.get('reconnects')}")
        if sp.get("error") and sp.get("error") != prev.get("sperr"):
            alert(f"VOICE ERROR {sp.get('error')}")
        usd, lim = (paid.get("month") or {}).get("usd", 0), paid.get("limit_usd") or 0
        if lim and usd >= lim * 0.9 and not prev.get("limwarn"):
            alert(f"PAID LIMIT near: ${usd:.2f} of ${lim:.2f} this month")
            prev["limwarn"] = True
        cur = (sp.get("current") or {}).get("thought_id"), sp.get("spoken")
        if cur != prev.get("cur"):
            last_spoken_change = time.time()
        loud = last_level["db"] > -40
        loud_since = (loud_since or time.time()) if loud else None
        if sid and loud_since and time.time() - loud_since > 60 and time.time() - last_spoken_change > 60:
            if not prev.get("silentwarn"):
                alert(f"NO NEW VOICE for 60 s while room is loud ({last_level['db']:.0f} dB) - singing or a stall?")
                prev["silentwarn"] = True
        elif time.time() - last_spoken_change < 5:
            prev["silentwarn"] = False
        if (tr.get("backlog") or 0) >= 5 and not prev.get("blwarn"):
            alert(f"TRANSLATION BACKLOG {tr.get('backlog')}")
        prev["blwarn"] = (tr.get("backlog") or 0) >= 5
        lag = sp.get("lag_s")
        if lag and lag > 25 and not prev.get("lagwarn"):
            alert(f"VOICE LAG {lag:.0f} s")
        prev["lagwarn"] = bool(lag and lag > 25)
        prev.update(sid=sid, pstate=paid.get("state"), speaking=paid.get("speaking"), reconn=paid.get("reconnects", 0),
                    sperr=sp.get("error"), cur=cur)
        time.sleep(5)


threading.Thread(target=audio, daemon=True).start()
alert(f"recorder started -> {OUT}")
try:
    status()
except Exception as e:  # noqa: BLE001
    alert(f"RECORDER CRASHED {e!r}")
    raise
