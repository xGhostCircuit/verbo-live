"""Learns songs vs speech for a future "don't translate songs" feature. Read-only.
music_features.csv (every 1 s): time, level, 8 s loudness range, low<300 Hz share, spectral flatness, centroid Hz,
  pause share (100 ms blocks >15 dB below the loud parts) - speech has many pauses, songs almost none.
music_periods.csv: start,end,seconds,avg features, OpenAI words spoken during it (= song lyrics translated).
Labels are a heuristic guess ("music?"); the audio_*.flac files hold the sound to label properly later."""
import json, os, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np, sounddevice as sd
GAIN = 10 ** (float(os.environ.get("WATCH_GAIN_DB", "0")) / 20)  # same boost as the app gives this input
OUT = Path(sys.argv[1]); PAID = Path.home() / "Library/Application Support/ChurchTranslate Pro/paid_logs"
feat = open(OUT / "music_features.csv", "a", buffering=1); per = open(OUT / "music_periods.csv", "a", buffering=1)
def now(): return datetime.now().strftime("%H:%M:%S")
def say(m): print(f"{now()} {m}", flush=True)
def words_between(a, b):
    n = 0
    for p in PAID.glob("ses_*.jsonl"):
        if p.stat().st_mtime < a: continue
        for l in open(p):
            try: e = json.loads(l)
            except ValueError: continue
            if e.get("kind") == "text" and a <= e["t"] <= b: n += len(e.get("delta", "").split())
    return n
idx = next(i for i, d in enumerate(sd.query_devices()) if os.environ.get("WATCH_DEVICE", "Scarlett") in d["name"] and d["max_input_channels"] > 0)
ch = sd.query_devices(idx)["max_input_channels"]
blocks = deque(maxlen=80); sec = []; state = "speech/quiet"; cand = None; start = None; acc = []
say("music watch started")
with sd.InputStream(device=idx, channels=ch, samplerate=16000, dtype="float32", blocksize=1600) as s:
    while True:
        x, _ = s.read(1600); m = x[:, 0].astype(np.float64) * GAIN
        blocks.append(20 * np.log10(np.sqrt((m ** 2).mean()) + 1e-9)); sec.append(m)
        if len(sec) < 10: continue
        a = np.concatenate(sec); sec = []
        sp = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2 + 1e-12; f = np.fft.rfftfreq(len(a), 1 / 16000)
        low = sp[f < 300].sum() / sp.sum(); flat = float(np.exp(np.log(sp).mean()) / sp.mean()); cen = float((f * sp).sum() / sp.sum())
        b = np.array(blocks); p95, p10 = np.percentile(b, 95), np.percentile(b, 10); rng = p95 - p10
        pauses = float((b < p95 - 15).mean())
        t = time.time()
        feat.write(f"{t:.1f},{p95:.1f},{rng:.1f},{low:.2f},{flat:.4f},{cen:.0f},{pauses:.2f}\n")
        music = p95 > -40 and rng < 9 and pauses < 0.08
        if music != (state == "music?"):
            cand = cand or t
            if t - cand >= (8 if music else 6):
                if music: state, start, acc = "music?", cand, []; say(f"MUSIC? started (loud {p95:.0f} dB, range {rng:.0f} dB, pauses {pauses:.0%})")
                else:
                    end = cand; w = words_between(start, end); fa = np.mean(acc, axis=0) if acc else [0] * 5
                    per.write(f"{start:.1f},{end:.1f},{end-start:.0f},{fa[0]:.1f},{fa[1]:.1f},{fa[2]:.2f},{fa[3]:.4f},{fa[4]:.0f},{w}\n")
                    say(f"MUSIC? ended after {end-start:.0f}s; AI spoke {w} English words during it (song lyrics translated)")
                    state = "speech/quiet"
                cand = None
        else: cand = None
        if state == "music?": acc.append([p95, rng, low, flat, cen])
