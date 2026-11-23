"""Source prosody analysis (step 13, E6): how the pastor said a sentence — measured, not guessed.

Per finalized English sentence, from the session audio: speaking rate, pitch level and range, loudness, final
contour (rise / fall / level) and acoustically stressed words (louder + higher than the rest of the sentence).
Everything is relative to this pastor's own running baseline. No emotion labels are produced: they would be a guess
(P5: "emotion labels treated as uncertain"); the planner only uses what is measured here.

DSP only (librosa pYIN + RMS), run in the dedicated prosody thread, never on the event loop.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SR = 16000
HOP = 160  # 10 ms frames
FRAME = 1024
FMIN, FMAX = 65.0, 400.0  # adult speaking voice
_FUNCTION = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "is", "are", "was",
             "were", "be", "it", "that", "this", "as", "by", "from", "i", "you", "he", "she", "we", "they", "his",
             "her", "our", "your", "their", "my", "me", "us", "him", "them", "uh", "um", "so", "but", "if"}  # fmt: skip


def semitones(hz: np.ndarray | float) -> np.ndarray | float:
    return 12.0 * np.log2(np.asarray(hz) / 100.0)


def clean_word(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


@dataclass
class Features:
    segment_id: str
    words: int
    duration_s: float
    words_per_s: float
    f0_median_st: float | None  # semitones re 100 Hz
    f0_range_st: float | None  # p90 - p10
    energy_db: float
    contour: str  # rise | fall | level | unknown
    voiced_ratio: float
    stressed: list[dict[str, Any]] = field(default_factory=list)  # {"index", "word", "score"}
    confidence: float = 0.0
    rate_rel: float | None = None  # this sentence's pace / the pastor's usual pace
    energy_rel_db: float | None = None
    pitch_rel_st: float | None = None
    ms: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {"words_per_s": round(self.words_per_s, 2), "rate_rel": _r(self.rate_rel),
                "energy_rel_db": _r(self.energy_rel_db, 1), "pitch_rel_st": _r(self.pitch_rel_st, 1),
                "range_st": _r(self.f0_range_st, 1), "contour": self.contour,
                "stressed": [s["word"] for s in self.stressed], "confidence": round(self.confidence, 2)}  # fmt: skip


def _r(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


def _z(xs: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(xs)
    out = np.zeros_like(xs)
    if ok.sum() >= 3 and np.nanstd(xs) > 1e-6:
        out[ok] = (xs[ok] - np.nanmean(xs)) / np.nanstd(xs)
    return out


def analyze(audio: np.ndarray, seg_start_s: float, words: list[tuple[str, float, float]], segment_id: str) -> Features:
    """`audio`: 16 kHz mono starting at `seg_start_s` (session clock); `words`: (text, start_s, end_s) session clock."""
    import librosa  # noqa: PLC0415

    t0 = time.perf_counter()
    n_words = len(words)
    dur = max(1e-3, len(audio) / SR)
    rms = librosa.feature.rms(y=audio, frame_length=FRAME, hop_length=HOP, center=True)[0]
    db = 20 * np.log10(rms + 1e-6)
    f0, voiced, _ = librosa.pyin(audio, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=FRAME, hop_length=HOP)
    f0 = np.where(voiced, f0, np.nan)
    st = np.asarray(semitones(np.where(np.isnan(f0), 100.0, f0)), dtype=float)
    st[np.isnan(f0)] = np.nan
    times = np.arange(len(db)) * HOP / SR + seg_start_s
    voiced_ratio = float(np.mean(~np.isnan(st))) if len(st) else 0.0
    speech_db = db[db > np.percentile(db, 30)] if len(db) else db
    energy = float(np.median(speech_db)) if len(speech_db) else -80.0
    vst = st[~np.isnan(st)]
    f0_med = float(np.median(vst)) if len(vst) >= 10 else None
    f0_rng = float(np.percentile(vst, 90) - np.percentile(vst, 10)) if len(vst) >= 10 else None
    span = (words[-1][2] - words[0][1]) if words else dur
    wps = n_words / max(span, 0.3)

    # stressed words: louder AND higher than the rest of this sentence (both measured per word)
    e_w, p_w = np.full(n_words, np.nan), np.full(n_words, np.nan)
    for i, (_w, a, b) in enumerate(words):
        m = (times >= a) & (times <= b)
        if m.sum() >= 3:
            e_w[i] = float(np.max(db[m]))
            ps = st[m & ~np.isnan(st)]
            if len(ps) >= 3:
                p_w[i] = float(np.percentile(ps, 90))
    stressed: list[dict[str, Any]] = []
    if n_words >= 5:
        score = _z(e_w) + _z(p_w)
        med_e = float(np.nanmedian(e_w)) if not np.all(np.isnan(e_w)) else 0.0
        for i in np.argsort(-score):
            w = clean_word(words[i][0])
            if len(stressed) >= 2 or score[i] < 2.2:
                break
            if w and w not in _FUNCTION and e_w[i] >= med_e + 3.0:
                stressed.append({"index": int(i), "word": words[i][0].strip(), "score": round(float(score[i]), 2)})

    # final contour: pitch slope over the last 0.4 s of voiced speech
    contour = "unknown"
    vi = np.where(~np.isnan(st))[0]
    if len(vi) >= 15:
        tail = vi[vi >= vi[-1] - 40]
        if len(tail) >= 8:
            slope = np.polyfit(times[tail], st[tail], 1)[0] * (times[tail][-1] - times[tail][0])
            contour = "rise" if slope > 2.0 else "fall" if slope < -2.0 else "level"
    conf = min(1.0, voiced_ratio * 2) * min(1.0, n_words / 6)
    return Features(segment_id, n_words, round(dur, 2), wps, f0_med, f0_rng, energy, contour, round(voiced_ratio, 2),
                    stressed, conf, ms=round((time.perf_counter() - t0) * 1000, 1))  # fmt: skip


class Baseline:
    """The pastor's usual pace / loudness / pitch: running medians of recent confident sentences."""

    def __init__(self, n: int = 40) -> None:
        self.rate: deque[float] = deque(maxlen=n)
        self.energy: deque[float] = deque(maxlen=n)
        self.pitch: deque[float] = deque(maxlen=n)

    def apply(self, f: Features) -> Features:
        if len(self.rate) >= 5:
            f.rate_rel = f.words_per_s / statistics.median(self.rate)
            f.energy_rel_db = f.energy_db - statistics.median(self.energy)
            if f.f0_median_st is not None and self.pitch:
                f.pitch_rel_st = f.f0_median_st - statistics.median(self.pitch)
        if f.confidence >= 0.5 and f.words >= 4:
            self.rate.append(f.words_per_s)
            self.energy.append(f.energy_db)
            if f.f0_median_st is not None:
                self.pitch.append(f.f0_median_st)
        return f


class AudioRing:
    """The last `seconds` of session audio (16 kHz mono), addressable by session time."""

    def __init__(self, seconds: float = 120.0) -> None:
        self.buf = np.zeros(int(seconds * SR), dtype=np.float32)
        self.total = 0  # samples received since the session started

    def append(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        n = len(self.buf)
        if len(x) >= n:
            self.buf[:] = x[-n:]
        else:
            self.buf = np.roll(self.buf, -len(x))
            self.buf[-len(x) :] = x
        self.total += len(x)

    def slice(self, start_s: float, end_s: float) -> np.ndarray | None:
        a, b = int(start_s * SR), int(end_s * SR)
        first = self.total - len(self.buf)
        if a < max(0, first) or b > self.total or b <= a:
            return None
        return self.buf[a - first : b - first].copy()
