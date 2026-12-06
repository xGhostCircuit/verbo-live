"""Live check of "Mute all" (owner 2026-12-06). READ-ONLY. Polls /api/session every 0.5 s and the phone probe's clip log.
mute_log.csv: time, event (on/off), seconds muted, translations made while muted, phone clips while muted.
Alarm: a phone clip that ARRIVES while muted (clips already playing when Mute was pressed arrive before it)."""
import json, sys, time, urllib.request
from datetime import datetime
from pathlib import Path
APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"; OUT = Path(sys.argv[1])
log = open(OUT / "mute_log.csv", "a", buffering=1); clips = OUT / "phone_delays.csv"
def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
def get():
    tok = (APP / "operator.token").read_text().strip()
    r = urllib.request.Request("http://127.0.0.1:8765/api/session", headers={"x-operator-token": tok})
    return json.load(urllib.request.urlopen(r, timeout=5))
def clip_times(since):
    out = []
    try:
        for l in open(clips):
            v = l.split(",", 7)
            if float(v[0]) > since: out.append((float(v[0]), v[7].strip()[:60]))
    except Exception: pass  # noqa: BLE001
    return out
muted = None; t_on = 0.0; done_on = 0; seen = time.time()
say("MUTE WATCH started")
while True:
    try:
        d = get(); m = bool(d["speech"].get("muted")); done = d["translation"].get("completed") or 0
    except Exception as e:  # noqa: BLE001
        say(f"mute watch: app not answering {e!r}"); time.sleep(3); continue
    now = time.time()
    if muted is not None and m != muted:
        if m:
            t_on, done_on = now, done; say("MUTE ALL turned ON"); log.write(f"{now:.1f},on,,,\n")
        else:
            n_clip = len([c for c in clip_times(t_on + 1.0) if c[0] < now])
            say(f"MUTE ALL turned OFF after {now - t_on:.0f}s ({done - done_on} sentences translated while muted, "
                f"{n_clip} phone clips arrived while muted)")
            log.write(f"{now:.1f},off,{now - t_on:.0f},{done - done_on},{n_clip}\n")
    elif muted is None:
        say(f"mute is {'ON' if m else 'off'} at start")
        if m: t_on, done_on = now, done
    muted = m
    if m:
        for t, txt in clip_times(max(seen, t_on + 1.0)):
            say(f"ALARM: PHONE GOT VOICE WHILE MUTED: {txt}")
    seen = now
    time.sleep(0.5)
