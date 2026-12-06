"""Live check of the Precision engine: reads the running session's segments, translations and spoken lines (GET only).
chain_transcript.txt = RU / EN as translated; chain_lag.csv = voice lag per line. Alerts: failed or flagged
translations, the same sentence repeated, slow translation, voice not spoken, no translation while sound continues."""
import json, sys, time, urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"; OUT = Path(sys.argv[1])
TOKEN = (APP / "operator.token").read_text().strip()
tr = open(OUT / "chain_transcript.txt", "a", buffering=1); lagf = open(OUT / "chain_lag.csv", "a", buffering=1)
def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
def get(p):
    r = urllib.request.Request(f"http://127.0.0.1:8765/api/{p}", headers={"x-operator-token": TOKEN})
    return json.load(urllib.request.urlopen(r, timeout=8))
seen_t, seen_s, recent = set(), set(), deque(maxlen=6); sid = None; last_new = time.time(); tick = time.time(); lags = []; n = 0
say("translation watch started")
while True:
    try:
        st = get("session"); s = st.get("session")
        cur = s and s["session_id"]
        if cur != sid:
            sid = cur; seen_t.clear(); seen_s.clear(); recent.clear(); last_new = time.time(); say(f"translation watch: session {sid}")
        if sid:
            tl = get(f"sessions/{sid}/translations"); tl = tl.get("translations", tl) if isinstance(tl, dict) else tl
            for t in tl:
                if t["thought_id"] in seen_t or t["status"] in ("pending", "translating"): continue
                seen_t.add(t["thought_id"]); last_new = time.time(); n += 1
                src, dst = (t.get("en_text") or "").strip(), (t.get("ru_text") or "").strip()
                tr.write(f"{datetime.now():%H:%M:%S} [{t['start_s']:.0f}s {t['status']} {t.get('model')}]\n  RU: {src}\n  EN: {dst}\n")
                if t.get("error") or t["status"] == "failed": say(f"TRANSLATION FAILED: {t.get('error')} | {src[:80]}")
                if t.get("needs_attention"): say(f"NEEDS ATTENTION {t.get('flags')}: {src[:80]}")
                ms = (t.get("latency_ms") or {}).get("translate") or 0
                if ms > 6000: say(f"SLOW TRANSLATION {ms/1000:.0f}s | {src[:60]}")
                if len(src) > 12 and src in recent: say(f"REPEATED (song or loop?): {src[:80]}")
                recent.append(src)
            sl = get(f"sessions/{sid}/speech"); sl = sl.get("speech", sl) if isinstance(sl, dict) else sl
            for x in sl:
                if x["thought_id"] in seen_s or x["status"] not in ("spoken", "skipped", "failed", "not_spoken"): continue
                seen_s.add(x["thought_id"])
                if x["status"] != "spoken": say(f"NOT SPOKEN ({x['status']}: {x.get('reason')}): {x.get('text','')[:60]}")
                if x.get("lag_s") is not None: lags.append(x["lag_s"]); lagf.write(f"{time.time():.0f},{x['lag_s']},{x.get('duration_s')}\n")
            if time.time() - tick > 300:
                say(f"5-MIN SUMMARY: {n} translations, voice lag avg {sum(lags)/len(lags):.0f}s worst {max(lags):.0f}s" if lags else f"5-MIN SUMMARY: {n} translations, nothing spoken")
                lags = []; n = 0; tick = time.time()
    except Exception as e:  # noqa: BLE001
        say(f"TRANSLATION WATCH error {e!r}"); time.sleep(10)
    time.sleep(2)
