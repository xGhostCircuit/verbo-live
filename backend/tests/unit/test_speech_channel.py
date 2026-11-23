"""Which mixer channel carries SPEECH (step 15). Real ActivityTracker, fed:
- speech: tests/fixtures/synthetic_sermon_16k.wav — a SYNTHETIC voice (macOS `say`), not a real recording;
- music: SYNTHETIC signals (sustained chords, legato singing, drums). The real-sermon measurements behind the
  thresholds are in docs/architecture/BENCHMARKS.md ("Speech channel")."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from churchtranslate.audio.auto import channel_choice
from churchtranslate.audio.routing import ActivityTracker, channel_levels

SR, B = 16000, 800  # 50 ms blocks, like the capture sources
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_sermon_16k.wav"
rng = np.random.default_rng(7)


@pytest.fixture(scope="module")
def speech():
    x, _ = sf.read(FIX, dtype="float32")
    return np.tile(x, 2)[: SR * 30]  # 30 s


def t(n):
    return np.arange(n) / SR


def pad(n):
    tt, out = t(n), np.zeros(n, dtype=np.float32)
    for i in range(int(tt[-1] // 2) + 1):
        m = (tt >= 2 * i) & (tt < 2 * i + 2)
        out[m] = sum(np.sin(2 * np.pi * f * (1 + 0.12 * (i % 4)) * tt[m]) for f in (220, 277, 330)) / 3 * 0.2
    return out


def singing(n):
    tt, out, pos = t(n), np.zeros(n, dtype=np.float32), 0.0
    while pos < tt[-1]:
        d, f0 = rng.uniform(0.6, 1.2), rng.choice([196, 220, 247, 262, 294])
        m = (tt >= pos) & (tt < pos + d)
        ph = 2 * np.pi * np.cumsum(np.full(m.sum(), f0)) / SR
        out[m] = (np.sin(ph) + 0.5 * np.sin(2 * ph)) * 0.15 * np.minimum(1, (tt[m] - pos) / 0.05)
        pos += d + 0.02
    return out


def drums(n, bpm=120):
    out = rng.normal(0, 0.002, n).astype(np.float32)
    for b in np.arange(0, n / SR, 60 / bpm / 2):
        i, k = int(b * SR), int(0.08 * SR)
        k = min(k, n - i)
        out[i : i + k] += rng.normal(0, 0.3, k) * np.exp(-np.arange(k) / SR * 40)
    return out


def quiet(n):
    return rng.normal(0, 1e-4, n).astype(np.float32)


def run(*chans):
    data = np.stack(chans, axis=1).astype(np.float32)
    tr = ActivityTracker(data.shape[1])
    for i in range(0, len(data) - B, B):
        tr.update(channel_levels(data[i : i + B], -50.0))
    return channel_choice(tr, data.shape[1])


def test_picks_the_talking_channel_not_the_band(speech):
    n = len(speech)
    assert run(pad(n), speech, drums(n), singing(n), quiet(n)) == ("pick", 1)


def test_music_alone_is_never_picked(speech):
    n = len(speech)
    assert run(pad(n), drums(n), singing(n), quiet(n))[0] == "music"
    assert run(quiet(n), quiet(n)) == ("wait", None)


def test_mic_channel_wins_over_the_main_mix_that_contains_it(speech):
    n = len(speech)
    main = speech * 0.8 + pad(n) * 0.05  # the mixer also sends its main mix (pastor + quiet keys) on 17/18
    chans = [quiet(n) for _ in range(18)]
    chans[4], chans[16], chans[17] = speech, main, main
    assert run(*chans) == ("pick", 4)


def test_stereo_main_mix_uses_both_sides_or_the_one_with_speech(speech):
    n = len(speech)
    assert run(speech, speech * 0.9) == ("both", None)
    assert run(quiet(n), speech) == ("pick", 1)


def test_two_different_people_talking_waits(speech):
    other = np.roll(speech, SR * 7)
    assert run(speech, other, quiet(len(speech)))[0] == "wait"


def test_a_mic_that_only_picks_up_bleed_is_not_chosen(speech):
    n = len(speech)
    chans = [quiet(n) for _ in range(12)]
    chans[2] = speech * 0.12 + quiet(n)  # choir mic: the pastor leaks in ~18 dB quieter
    chans[7] = speech  # the pastor's own mic
    chans[10] = chans[11] = speech * 0.7  # main mix
    assert run(*chans) == ("pick", 7)
