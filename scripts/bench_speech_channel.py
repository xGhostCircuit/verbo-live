"""Speech-channel benchmark (step 15): a SIMULATED 18-channel mixer built from REAL sermon speech (data/sermons,
not in git) + SYNTHETIC music, mic bleed and main mix. Run from backend/: uv run python ../scripts/bench_speech_channel.py"""
import sys, numpy as np, soundfile as sf
sys.path.insert(0, "tests/unit")
import test_speech_channel as T
from churchtranslate.audio.auto import channel_choice
from churchtranslate.audio.routing import ActivityTracker, channel_levels
SR, B = 16000, 800
files = ["../data/sermons/20261104_sermon-video-B.wav", "../data/sermons/20261109_an English sermon video.wav"]
rng = np.random.default_rng(3)
res = {"right": 0, "wrong": 0, "wait": 0, "music": 0}
music_only = {"picked": 0, "not": 0}
first_pick_s = []
for f in files:
    info = sf.info(f); dur = int(info.duration)
    for start in range(120, dur - 60, 150):  # a 20 s window every 2.5 min
        x, _ = sf.read(f, start=start * SR, stop=(start + 20) * SR, dtype="float32")
        n = len(x); ch = int(rng.integers(0, 16))
        chans = [T.quiet(n) for _ in range(18)]
        chans[(ch + 3) % 16], chans[(ch + 7) % 16], chans[(ch + 11) % 16] = T.pad(n), T.drums(n, int(rng.integers(70, 150))), T.singing(n)
        chans[ch] = x
        for k, g in ((1, 0.15), (5, 0.08)):  # bleed into two other mics, 16 and 22 dB quieter
            chans[(ch + 16 - k) % 16] = chans[(ch + 16 - k) % 16] + x * g
        main = x * 0.8 + T.pad(n) * 0.05
        chans[16], chans[17] = main, main
        data = np.stack(chans, 1)
        tr = ActivityTracker(18); got = None
        for i in range(0, n - B, B):
            tr.update(channel_levels(data[i:i + B], -50.0))
            if i % (SR * 1) == 0 and i >= SR * 6 and got is None:
                a, c = channel_choice(tr, 18)
                if a == "pick":
                    got = c; first_pick_s.append(i / SR)
        a, c = channel_choice(tr, 18)
        if got is None:
            res["wait" if a == "wait" else "music" if a == "music" else "wrong"] += 1
        else:
            res["right" if got == ch else "wrong"] += 1
        # same window, speech removed: only the band + quiet channels
        chans[ch] = T.quiet(n); chans[16] = chans[17] = T.pad(n) * 0.3
        for k in (1, 5):
            chans[(ch + 16 - k) % 16] = T.quiet(n)
        chans[(ch + 3) % 16], chans[(ch + 7) % 16], chans[(ch + 11) % 16] = T.pad(n), T.drums(n, 100), T.singing(n)
        tr = ActivityTracker(18); data = np.stack(chans, 1)
        for i in range(0, n - B, B):
            tr.update(channel_levels(data[i:i + B], -50.0))
        music_only["picked" if channel_choice(tr, 18)[0] == "pick" else "not"] += 1
tot = sum(res.values())
print(f"windows: {tot} (20 s each, real sermon speech from 2 services)")
print(res, f"right {res['right']/tot:.0%}")
print("first pick after (s): median", np.median(first_pick_s), "p90", np.percentile(first_pick_s, 90))
print("band only, no speech:", music_only)
