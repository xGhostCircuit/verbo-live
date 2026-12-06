"""Live song monitor with Apple SoundAnalysis (macOS built-in, offline). READ-ONLY: never mutes or changes the app.
Feeds the room input (WATCH_DEVICE, +WATCH_GAIN_DB like the app) to scripts/macos/sa_live/sa_stream.
sa_live.csv: wall time + speech, singing, choir_singing, music, piano, organ, applause, silence scores, top label.
sa_periods.csv: song start/end with the 11-29 best settings (speech<0.1 & max(sing,choir,music)>0.3 for 4 results
= song; speech>0.4 and > musical for 2 results = speech again). TEST label only: this is what a hold WOULD do."""
import os, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path
import numpy as np, sounddevice as sd
from churchtranslate.audio.boost import InputBoost  # the app's own boost (backs off when loud)
GAIN = 10 ** (float(os.environ.get("WATCH_GAIN_DB", "0")) / 20); OUT = Path(sys.argv[1])
BIN = Path(__file__).parent / "macos/sa_live/sa_stream"
raw = open(OUT / "sa_live.csv", "a", buffering=1); per = open(OUT / "sa_periods.csv", "a", buffering=1)
def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
idx = next(i for i, d in enumerate(sd.query_devices()) if os.environ.get("WATCH_DEVICE", "Scarlett") in d["name"] and d["max_input_channels"] > 0)
ch = sd.query_devices(idx)["max_input_channels"]
p = subprocess.Popen([str(BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=False, bufsize=0)
t0 = None
BOOST = InputBoost(16000); BOOST_DB = float(os.environ.get("WATCH_GAIN_DB", "0"))
def reader():
    song = False; c = 0; start = None
    for line in p.stdout:
        v = line.decode().strip().split(",")
        if len(v) < 10: continue
        t = t0 + float(v[0]); s = [float(x) for x in v[1:9]]
        raw.write(f"{t:.1f}," + ",".join(v[1:]) + "\n")
        musical = max(s[1], s[2], s[3])
        on = s[0] < 0.1 and musical > 0.3; off = s[0] > 0.4 and s[0] > musical
        c = c + 1 if (off if song else on) else 0
        if c >= (2 if song else 4):
            song = not song; c = 0
            if song:
                start = t; say(f"SONG detected (Apple sound labels: top={v[9]}, singing {s[1]:.2f}, music {s[3]:.2f}, speech {s[0]:.2f})")
            else:
                say(f"SPEECH again - song lasted {t - start:.0f}s"); per.write(f"{start:.1f},{t:.1f},{t - start:.0f}\n")
threading.Thread(target=reader, daemon=True).start()
say("APPLE SOUND MONITOR started (test label only, changes nothing)")
with sd.InputStream(device=idx, channels=ch, samplerate=16000, dtype="float32", blocksize=1600) as st:
    while True:
        x, _ = st.read(1600)
        if t0 is None: t0 = time.time()
        p.stdin.write(BOOST.process(x[:, :1], BOOST_DB)[:, 0].astype(np.float32).tobytes())
