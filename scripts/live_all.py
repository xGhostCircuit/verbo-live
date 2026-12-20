"""Starts every live monitor when a session starts in the app and stops them 2 min after it ends (a new session
starts them again). Restarts a monitor that dies. Usage: live_all.py OUT   (env WATCH_DEVICE, WATCH_GAIN_DB)"""
import json, os, signal, subprocess, sys, time, urllib.request
from datetime import datetime
from pathlib import Path
OUT = Path(sys.argv[1]); HERE = Path(__file__).parent; KEEP_S = 120
TOK = Path.home() / "Library/Application Support/ChurchTranslate Pro/operator.token"
JOBS = {s: [f"{s}.py", str(OUT)] for s in ("live_watch", "live_watch2", "live_chain", "delay_watch", "phone_probe",
        "music_watch", "song_learn", "song_sa_live", "mute_watch", "learn_local")}
JOBS |= {f"x_{m}": ["live_extra.py", str(OUT), m] for m in ("sound_loss", "raw_audio", "app_log", "network",
         "phone_tap", "phone_sound", "sentences")}
log = open(OUT / "launcher.log", "a", buffering=1); run, deaths = {}, {}
def say(m):
    line = f"{datetime.now():%H:%M:%S} {m}"; log.write(line + "\n"); print(line, flush=True)
def start(n):
    run[n] = subprocess.Popen([sys.executable, str(HERE / JOBS[n][0]), *JOBS[n][1:]], stdout=open(OUT / f"{n}.out", "a"), stderr=subprocess.STDOUT)
def stop(*_):
    for p in run.values(): p.terminate()
    run.clear()
signal.signal(signal.SIGTERM, lambda *_: (stop(), sys.exit(0)))
say("LAUNCHER ready: waiting for Start"); sid = None; gone = 0.0
while True:
    try:
        r = urllib.request.Request("http://127.0.0.1:8765/api/session", headers={"x-operator-token": TOK.read_text().strip()})
        s = json.load(urllib.request.urlopen(r, timeout=5)).get("session"); cur = s and s["session_id"]
    except Exception: cur = None  # noqa: BLE001
    if cur and cur != sid:
        for n in JOBS:
            if n not in run: start(n)
        say(f"SESSION STARTED {cur}: {len(run)} monitors running")
    if sid and not cur: gone = time.time(); say("SESSION ENDED (or app not answering)")
    if run and not cur and time.time() - gone > KEEP_S: stop(); say("MONITORS STOPPED")
    for n, p in list(run.items()):
        if p.poll() is not None:
            deaths[n] = deaths.get(n, 0) + 1
            if deaths[n] <= 5: say(f"MONITOR {n} died (exit {p.returncode}), restarted"); start(n)
            else: run.pop(n); say(f"MONITOR {n} gave up after 5 restarts")
    sid = cur; time.sleep(1)
