"""Live learning for the FREE LOCAL AI (owner 2026-12-06: "good time to learn for local AI during live service").
READ-ONLY. Every 30 s of service it lines up, for the same audio:
  local hearing (mlx Whisper segments)  vs  paid hearing (OpenAI, paid_logs/<session>-cloud.jsonl)
  local translation (Qwen)              vs  paid translation (Claude)   + checker flags
  room sound (Apple labels in sa_live.csv), Mute all state, room audio file (audio_NNN.flac)
learn_pairs.jsonl: one line per 30 s window (training / evaluation material for the local AI).
Prints a line when the local AI clearly differs from the paid one (the paid result is a reference, not the truth)."""
import json, sys, time, urllib.request
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"; OUT = Path(sys.argv[1]); WIN = 30.0
out = open(OUT / "learn_pairs.jsonl", "a", buffering=1)
def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
def get(p):
    tok = (APP / "operator.token").read_text().strip()
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:8765/api/{p}",
                                                                   headers={"x-operator-token": tok}), timeout=10))
def lst(d, k): return d.get(k, d) if isinstance(d, dict) else d
def words(s): return [w.strip(".,!?;:«»\"'…").lower() for w in s.split() if w.strip(".,!?;:«»\"'…")]
def diff(a, b):
    a, b = words(a), words(b)
    return round(1 - SequenceMatcher(None, a, b, autojunk=False).ratio(), 2) if (a or b) else 0.0
def labels(t0, t1):
    c = {}
    try:
        for l in open(OUT / "sa_live.csv"):
            v = l.split(",")
            if t0 <= float(v[0]) < t1: c[v[9].strip()] = c.get(v[9].strip(), 0) + 1
    except Exception: pass  # noqa: BLE001
    return c
def muted_during(t0, t1):
    on, state = False, False
    try:
        for l in open(OUT / "mute_log.csv"):
            v = l.split(","); t = float(v[0]); s = v[1] == "on"
            if t < t0: state = s
            elif t < t1: on = on or s
    except Exception: pass  # noqa: BLE001
    return on or state
def audio_at(t):
    best = None
    for f in sorted(OUT.glob("audio_*.flac")):
        if f.stat().st_birthtime <= t: best = f
    return (best.name, round(t - best.stat().st_birthtime, 1)) if best else (None, None)
done: dict[str, float] = {}
say("LOCAL-AI LEARNER started")
while True:
    try:
        s = get("session").get("session")
        if not s: time.sleep(10); continue
        sid, st = s["session_id"], s["started"]; upto = done.get(sid, 0.0)
        now_s = time.time() - st
        if now_s - upto < WIN + 15: time.sleep(5); continue  # 15 s margin: translations of the window are finished
        segs = lst(get(f"sessions/{sid}/segments"), "segments"); trs = lst(get(f"sessions/{sid}/translations"), "translations")
        heard = []
        for f in (APP / "paid_logs").glob(f"{sid}*.jsonl"):
            for l in open(f):
                try: e = json.loads(l)
                except ValueError: continue
                if e.get("kind") == "heard": heard.append(e)
        while now_s - upto >= WIN + 15:
            a, b = upto, upto + WIN; upto = b
            loc_en = " ".join(x["verbatim_text"] for x in segs if a <= x["start_s"] < b)
            paid_en = " ".join(e["text"] for e in heard if "text" in e and a <= e.get("start_s", -1) < b)
            # Instant (GPT-Live) logs word pieces ("delta") with the wall clock, about 1 s after they were said
            paid_en += "".join(e["delta"] for e in heard if "delta" in e and st + a + 1 <= e["t"] < st + b + 1)
            paid_en = paid_en.strip()
            inw = [t for t in trs if a <= t["start_s"] < b and t.get("ru_text")]
            loc = [t for t in inw if "mlx" in (t.get("model") or "") or "Qwen" in (t.get("model") or "")]
            paid = [t for t in inw if t not in loc]
            rec = {"session": sid, "t0": round(st + a, 1), "t1": round(st + b, 1), "window_s": [a, b],
                   "audio": audio_at(st + a), "sound": labels(st + a, st + b), "muted": muted_during(st + a, st + b),
                   "local_en": loc_en, "paid_en": paid_en, "hearing_diff": diff(loc_en, paid_en),
                   "local_ru": " ".join(t["ru_text"] for t in loc), "paid_ru": " ".join(t["ru_text"] for t in paid),
                   "local_src": " ".join(t["en_text"] for t in loc), "paid_src": " ".join(t["en_text"] for t in paid),
                   "flags": sorted({f.get("code", "") for t in inw for f in (t.get("flags") or [])} - {""}),
                   "models": sorted({t.get("model") or "" for t in inw})}
            rec["translation_diff"] = diff(rec["local_ru"], rec["paid_ru"])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            when = datetime.fromtimestamp(st + a).strftime("%H:%M:%S")
            song = max(rec["sound"], key=rec["sound"].get) if rec["sound"] else "?"
            if loc_en and paid_en and rec["hearing_diff"] >= 0.5 and song == "speech":
                say(f"LOCAL HEARING DIFFERS {int(rec['hearing_diff']*100)}% at {when}: local «{loc_en[:70]}» | paid «{paid_en[:70]}»")
            if rec["local_ru"] and rec["paid_ru"] and rec["translation_diff"] >= 0.7 and song == "speech":
                say(f"LOCAL TRANSLATION DIFFERS {int(rec['translation_diff']*100)}% at {when}: local «{rec['local_ru'][:60]}» | paid «{rec['paid_ru'][:60]}»")
        done[sid] = upto
    except Exception as e:  # noqa: BLE001
        say(f"learner: {e!r}"); time.sleep(10)
