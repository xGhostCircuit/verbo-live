"""Learns congregation songs for a future "don't translate songs" feature. READ-ONLY: it never mutes or changes the app.
song_features.csv every 1 s: time, level p95, 8 s range, pause share, low share, flatness, centroid, pitch steadiness,
  harmonic peakiness, speech-recognizer words in the last 10 s, guess. song_words.csv: recognized RU + EN per time.
song_periods.csv: guessed song start/end. The guess is a heuristic to be checked against the sound (audio_*.flac):
steady sung notes (the main spectral peaks hold still from one 100 ms block to the next) with few pauses."""
import json, os, sys, threading, time, urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np, sounddevice as sd
GAIN = 10 ** (float(os.environ.get("WATCH_GAIN_DB", "0")) / 20); OUT = Path(sys.argv[1])
APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"; TOKEN = (APP / "operator.token").read_text().strip()
feat = open(OUT / "song_features.csv", "a", buffering=1); per = open(OUT / "song_periods.csv", "a", buffering=1); wf = open(OUT / "song_words.csv", "a", buffering=1)
words: deque = deque(maxlen=400)
def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
def get(p):
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:8765/api/{p}", headers={"x-operator-token": TOKEN}), timeout=8))
def texts():
    seen = set()
    while True:
        try:
            s = get("session").get("session")
            if s:
                d = get(f"sessions/{s['session_id']}/translations"); d = d.get("translations", d) if isinstance(d, dict) else d
                for t in d:
                    if t["thought_id"] in seen or not t.get("ru_text"): continue
                    seen.add(t["thought_id"]); a = s["started"] + t["start_s"]; b = s["started"] + t.get("end_s", t["start_s"])
                    k = len(t["en_text"].split()); words.append((a, b, k))
                    wf.write(json.dumps([round(a, 1), round(b, 1), k, t["en_text"], t["ru_text"]], ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            print(f"{datetime.now():%H:%M:%S} song text read failed {e!r}", file=sys.stderr)
        time.sleep(3)
threading.Thread(target=texts, daemon=True).start()
idx = next(i for i, d in enumerate(sd.query_devices()) if os.environ.get("WATCH_DEVICE", "Scarlett") in d["name"] and d["max_input_channels"] > 0)
ch = sd.query_devices(idx)["max_input_channels"]
lv = deque(maxlen=80); steady = deque(maxlen=80); votes = deque(maxlen=20); prev = None; sec = []; song = False; start = 0.0
win = np.hanning(4800); f = np.fft.rfftfreq(4800, 1 / 48000); band = (f >= 150) & (f < 3000)
say("SONG LEARNER started")
with sd.InputStream(device=idx, channels=ch, samplerate=48000, dtype="float32", blocksize=4800) as s:
    while True:
        x, _ = s.read(4800); m = x[:, 0].astype(np.float64) * GAIN
        lv.append(20 * np.log10(np.sqrt((m**2).mean()) + 1e-9)); S = np.abs(np.fft.rfft(m * win))[band]; S = S / (np.linalg.norm(S) + 1e-12)
        steady.append(float(S @ prev) if prev is not None else 0.0); prev = S; sec.append(m)
        if len(sec) < 10: continue
        a = np.concatenate(sec); sec = []; sp = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2 + 1e-15; g = np.fft.rfftfreq(len(a), 1 / 48000)
        sp, g = sp[(g > 80) & (g < 8000)], g[(g > 80) & (g < 8000)]
        low = sp[g < 300].sum() / sp.sum(); flat = float(np.exp(np.log(sp).mean()) / sp.mean()); cen = float((g * sp).sum() / sp.sum())
        peaky = float(np.sort(sp)[-40:].sum() / sp.sum()); b = np.array(lv); p95, p10 = np.percentile(b, 95), np.percentile(b, 10); pauses = float((b < p95 - 12).mean()); sd_ = float(np.median(steady))
        t = time.time(); recent = sum(k for (u, v, k) in words if v > t - 15)
        votes.append(p95 > -45 and sd_ > 0.6 and pauses < 0.12)
        share = sum(votes) / len(votes); g_ = share > 0.7 if not song else share > 0.35
        feat.write(f"{t:.1f},{p95:.1f},{p95-p10:.1f},{pauses:.2f},{low:.2f},{flat:.5f},{cen:.0f},{sd_:.3f},{peaky:.3f},{recent},{int(g_)}\n")
        if g_ != song and len(votes) == 20:
            song = g_
            if song: start = t - 14; say(f"SONG? started (steady notes {sd_:.2f}, pauses {pauses:.0%}, loud {p95:.0f} dB)")
            else:
                time.sleep(0); k = sum(k for (u, v, k) in words if u >= start); per.write(f"{start:.1f},{t:.1f},{t-start:.0f},{k}\n"); say(f"SONG? ended after {t-start:.0f}s ({k} source words translated during it)")
