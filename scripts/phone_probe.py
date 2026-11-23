"""Acts as one phone on the public site (through Cloudflare) and plays the clips in a SIMULATED phone queue
(in order, never overlapping, like listen.js). Logs per clip: arrival, download, length, when the phone would start
it, delay behind the church voice, cut-outs (silence between clips while speech continues), repeats. Read-only."""
import asyncio, json, re, subprocess, sys, tempfile, time, urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
import websockets
BASE = "church.example.org"; UA = "Mozilla/5.0 (iPhone) phone-probe"
OUT = Path(sys.argv[1]); log = open(OUT / "phone_delays.csv", "a", buffering=1)
def now(): return datetime.now().strftime("%H:%M:%S")
def say(m): print(f"{now()} {m}", flush=True)
def fetch(url):
    t = time.time(); b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=15).read()
    dl = time.time() - t
    with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
        f.write(b); f.flush()
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f.name], capture_output=True, text=True)
    try: dur = float(r.stdout.strip())
    except ValueError: dur = 0.0
    return dl, len(b), dur
def norm(s): return re.sub(r"[^\w ]", "", s.lower()).split()
PAID = Path.home() / "Library/Application Support/ChurchTranslate Pro/paid_logs"
def church_time(txt):
    """When the church computer's OpenAI voice produced this clip's first words (from the paid log)."""
    want = norm(txt)[:4]
    if not want: return None
    logs = sorted((p for p in PAID.glob("ses_*.jsonl") if "-cloud" not in p.name), key=lambda p: p.stat().st_mtime)
    if not logs: return None
    words = []
    for l in open(logs[-1]):
        try: e = json.loads(l)
        except ValueError: continue
        if e.get("kind") == "text":
            for w in norm(e.get("delta", "")): words.append((w, e["t"]))
    for i in range(len(words) - len(want), -1, -1):  # latest match
        if [w for w, _ in words[i:i + len(want)]] == want: return words[i][1]
    return None
async def main():
    seen_ids, seen_seq, last_texts = set(), set(), deque(maxlen=6)
    play_end = 0.0; stats = {"clips": 0, "cut": 0, "rep": 0, "delays": []}; tick = time.time(); first = True
    while True:
        try:
            async with websockets.connect(f"wss://{BASE}/ws", user_agent_header=UA, ping_interval=20, open_timeout=15) as ws:
                say("PHONE PROBE connected via Cloudflare")
                async for m in ws:
                    ev = json.loads(m); d = ev.get("data") or {}; t_arr = time.time()
                    if ev.get("type") == "session": play_end = 0.0; say(f"phone sees session {d.get('id')}")
                    if ev.get("type") != "speak":
                        if time.time() - tick > 60 and stats["clips"]: pass
                        else: continue
                    else:
                        if first: say(f"first clip fields: {sorted(d)}"); first = False
                        txt = (d.get("text") or d.get("spoken_text") or "").strip(); sid, seq = d.get("id"), d.get("audio") or ev.get("seq")  # audio URL is unique; event seq restarts with the app
                        if seq in seen_seq: stats["rep"] += 1; say(f"PHONE REPEAT: same clip sent twice (seq {seq}) | {txt[:60]}"); continue
                        seen_seq.add(seq)
                        w = norm(txt)
                        for old in last_texts:
                            if w and (w == old or (len(w) >= 3 and " ".join(w) in " ".join(old)) or (len(w) >= 4 and len(old) >= 4 and w[:4] == old[-4:])):
                                stats["rep"] += 1; say(f"PHONE REPEAT: words said again | {txt[:70]}"); break
                        last_texts.append(w)
                        url = d.get("audio", ""); url = url if url.startswith("http") else f"https://{BASE}{url}"
                        try: dl, size, dur = await asyncio.to_thread(fetch, url)
                        except Exception as e: say(f"PHONE AUDIO DOWNLOAD FAILED {e!r} | {txt[:50]}"); stats["cut"] += 1; continue
                        ready = t_arr + dl
                        st = church_time(txt)
                        age = float(d.get("age_ms") or 0) / 1000; due = (t_arr - age + 4.0) if age > 1.0 else t_arr  # as listen.js
                        start = max(ready, play_end, due)
                        gap = start - play_end if play_end else 0.0
                        if play_end and 2.5 < gap < 15 and ready > max(play_end, due):
                            stats["cut"] += 1; say(f"PHONE CUT-OUT: {gap:.1f}s silence before next clip (clip arrived late; download {dl:.1f}s) | {txt[:50]}")
                        play_end = start + dur
                        delay = (start - st) if st else None
                        if delay is not None: stats["delays"].append(delay)
                        stats["clips"] += 1
                        log.write(f"{t_arr:.2f},{dl:.2f},{size},{dur:.2f},{start:.2f},{gap:.2f},{'' if delay is None else round(delay,2)},\"{txt[:100]}\"\n")
                        if delay and delay > 8: say(f"PHONE LAG: phone plays this {delay:.0f}s after the church voice | {txt[:50]}")
                    if time.time() - tick > 60 and stats["clips"]:
                        dl_ = stats["delays"]; a = f"lag avg {sum(dl_)/len(dl_):.1f}s worst {max(dl_):.1f}s" if dl_ else "lag n/a"
                        say(f"PHONE last min: {stats['clips']} clips, {a}, cut-outs {stats['cut']}, repeats {stats['rep']}")
                        stats = {"clips": 0, "cut": 0, "rep": 0, "delays": []}; tick = time.time()
        except Exception as e:
            say(f"PHONE PROBE disconnected: {e!r}; retry in 5 s"); await asyncio.sleep(5)
asyncio.run(main())
