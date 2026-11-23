"""Live delay watch: groups OpenAI's English into the phrases phones receive (a phrase reaches phones only when it
ends: 0.6 s pause in the voice, or ~20 s max). Logs per phrase: words, length = extra delay phones get on its first
word. Prints a line per long phrase and a 1-minute summary. Read-only."""
import json, sys, time
from datetime import datetime
from pathlib import Path
logs = Path.home() / "Library/Application Support/ChurchTranslate Pro/paid_logs"
out = open(Path(sys.argv[1]) / "delays.csv", "a", buffering=1)
cur = fh = None; ph = []; last_t = 0; mins = []; tick = time.time()
def now(): return datetime.now().strftime("%H:%M:%S")
def close():
    global ph
    if ph:
        L = ph[-1][0] - ph[0][0] + 0.6; txt = "".join(d for _, d in ph).strip()
        out.write(f"{ph[0][0]:.1f},{L:.1f},{len(txt.split())},\"{txt[:120]}\"\n"); mins.append(L)
        if L > 8: print(f"{now()} PHONE DELAY: phrase {L:.0f}s long -> phones hear its first word ~{L+1:.0f}s late | {txt[:70]}", flush=True)
    ph = []
while True:
    newest = max((p for p in logs.glob("ses_*.jsonl") if "-cloud" not in p.name), key=lambda p: p.stat().st_mtime, default=None)
    if newest and newest != cur: cur, fh = newest, open(newest); fh.seek(0, 2); print(f"{now()} delay watch on {newest.stem}", flush=True)
    line = fh.readline() if fh else ""
    if line:
        e = json.loads(line)
        if e.get("kind") == "text":
            if ph and e["t"] - ph[-1][0] > 0.6: close()
            ph.append((e["t"], e.get("delta", "")))
    else:
        if ph and time.time() - ph[-1][0] > 1.5: close()
        time.sleep(0.2)
    if time.time() - tick > 60:
        if mins: print(f"{now()} DELAY last min: {len(mins)} phrases, phones avg {sum(mins)/len(mins)+1:.0f}s / worst {max(mins)+1:.0f}s late; computer voice ~2-5s", flush=True)
        mins = []; tick = time.time()
