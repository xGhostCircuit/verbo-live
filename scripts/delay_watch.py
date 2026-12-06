"""Live delay monitor (2026-12-06): for every sentence the voice speaks, how long after the pastor said it.
Splits the delay into: translation ready (hearing + translating) and waiting for the voice (queue).
Writes delays.csv in the output folder; prints a summary every minute and every very slow sentence."""

import csv
import json
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
TOKEN = (Path.home() / "Library/Application Support/ChurchTranslate Pro/operator.token")
API = "http://127.0.0.1:8765"


def get(path):
    req = urllib.request.Request(API + path, headers={"x-operator-token": TOKEN.read_text().strip()})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


csv_path = OUT / "delays.csv"
new = not csv_path.exists()
f = csv_path.open("a", newline="")
w = csv.writer(f)
if new:
    w.writerow(["sid", "seq", "words", "pastor_start", "pastor_end", "tr_ready", "voice_start", "voice_dur",
                "first_word_to_voice", "last_word_to_voice", "translate_s", "queue_s", "model", "muted", "text"])
done, recent, last_sum, last_lost = set(), [], time.time(), 0.0
while True:
    try:
        s = get("/api/session")
        sess = s.get("session")
        if not sess:
            time.sleep(5)
            continue
        sid = sess["session_id"]
        # audio seconds -> wall clock from what the app has RECEIVED, not the start time: lost input (USB drop-outs,
        # live 2026-12-06: 41 s missing) would otherwise add a false constant delay to every sentence
        t0 = time.time() - (s.get("asr") or {}).get("received_s", 0.0)
        lost = round(t0 - sess["started"], 1)
        if lost > 3 and lost > last_lost + 3:
            say(f"AUDIO LOST: {lost:.0f}s of sound never reached the app since this session started (input drop-outs)")
        last_lost = max(last_lost, lost)
        tr = {t["thought_id"]: t for t in get(f"/api/sessions/{sid}/translations")["translations"]}
        sp = get(f"/api/sessions/{sid}/speech")
        sp = sp.get("speech", sp) if isinstance(sp, dict) else sp
        for x in sp:
            key = (sid, x["thought_id"])
            if key in done or not x.get("started_at_ms") or x.get("status") not in ("playing", "spoken"):
                continue
            t = tr.get(x["thought_id"])
            if not t:
                continue
            done.add(key)
            ps, pe = t0 + t["start_s"], t0 + t["end_s"]
            ready = (t.get("created_at_ms") or 0) / 1000
            vs = x["started_at_ms"] / 1000
            row = dict(first=vs - ps, last=vs - pe, trans=ready - pe if ready else None,
                       queue=vs - ready if ready else None, words=len(t["en_text"].split()))
            recent.append(row)
            w.writerow([sid, t["sequence"], row["words"], round(ps, 2), round(pe, 2), round(ready, 2), round(vs, 2),
                        x.get("duration_s"), round(row["first"], 2), round(row["last"], 2),
                        round(row["trans"], 2) if row["trans"] is not None else "",
                        round(row["queue"], 2) if row["queue"] is not None else "", t["model"],
                        x.get("muted"), (x.get("text") or "")[:80]])
            f.flush()
            if row["last"] > 12:
                say(f"SLOW: voice started {row['last']:.0f}s after the pastor's last word "
                    f"(translation ready after {row['trans']:.1f}s, then waited {row['queue']:.1f}s for the voice; "
                    f"{row['words']} words) | {(x.get('text') or '')[:50]}")
        if time.time() - last_sum >= 60 and recent:
            def med(k):
                v = sorted(r[k] for r in recent if r[k] is not None)
                return v[len(v) // 2] if v else float("nan")
            worst = max(r["last"] for r in recent)
            say(f"DELAY last min ({len(recent)} sentences): pastor's FIRST word -> voice {med('first'):.1f}s | "
                f"LAST word -> voice {med('last'):.1f}s (worst {worst:.1f}s) = translation {med('trans'):.1f}s + "
                f"waiting for voice {med('queue'):.1f}s | {st.mean(r['words'] for r in recent):.0f} words/sentence")
            recent, last_sum = [], time.time()
    except Exception as e:  # noqa: BLE001
        say(f"delay watch: {e!r}")
    time.sleep(2)
