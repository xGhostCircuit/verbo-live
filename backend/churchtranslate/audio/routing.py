"""Channel routing, metering, speech-activity analysis and light DSP.

All functions operate on float32 blocks shaped (frames, channels) in [-1, 1].
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from churchtranslate.contracts import (
    AudioRoutingProfile,
    ChannelActivitySuggestion,
    ChannelLevel,
    RoutingMode,
)

SILENCE_DBFS = -120.0
CLIP_THRESHOLD = 0.999


def to_dbfs(x: float) -> float:
    return float(20 * np.log10(x)) if x > 1e-6 else SILENCE_DBFS


def channel_levels(block: np.ndarray, active_dbfs: float) -> list[ChannelLevel]:
    peaks = np.max(np.abs(block), axis=0)
    rms = np.sqrt(np.mean(np.square(block, dtype=np.float64), axis=0))
    levels = []
    for ch in range(block.shape[1]):
        r = to_dbfs(float(rms[ch]))
        levels.append(
            ChannelLevel(
                channel=ch,
                peak_dbfs=round(to_dbfs(float(peaks[ch])), 1),
                rms_dbfs=round(r, 1),
                clipping=bool(peaks[ch] >= CLIP_THRESHOLD),
                active=r > active_dbfs,
            )
        )
    return levels


class RoutingError(ValueError):
    pass


def validate_routing(profile: AudioRoutingProfile, available_channels: int) -> None:
    chans = profile.selected_channels
    if not chans:
        raise RoutingError("Select at least one input channel.")
    bad = [c for c in chans if c < 0 or c >= available_channels]
    if bad:
        raise RoutingError(f"Channel(s) {[c + 1 for c in bad]} do not exist; the device exposes {available_channels}.")
    if profile.mode == RoutingMode.SINGLE and len(chans) != 1:
        raise RoutingError("Single-channel mode needs exactly one channel.")
    if profile.mode == RoutingMode.STEREO_PAIR and len(chans) != 2:
        raise RoutingError("Stereo-pair mode needs exactly two channels.")


def route_to_mono(block: np.ndarray, profile: AudioRoutingProfile) -> np.ndarray:
    """Select/mix device channels into one mono float32 signal for ASR.

    SINGLE: one channel. STEREO_PAIR: average of two (mono downmix).
    CUSTOM_MIX: sum of selected channels with per-channel gain, scaled by 1/N
    and hard-limited, so adding channels never clips the ASR feed.
    """
    gains = {c.channel: (0.0 if c.muted else 10 ** (c.gain_db / 20)) for c in profile.channel_configs}
    chans = profile.selected_channels
    weights = np.array([gains.get(c, 1.0) for c in chans], dtype=np.float32)
    selected = block[:, chans].astype(np.float32, copy=False)
    if profile.mode == RoutingMode.SINGLE:
        mono = selected[:, 0] * weights[0]
    else:
        mono = (selected * weights).sum(axis=1) / len(chans)
    return np.clip(mono, -1.0, 1.0).astype(np.float32)


class HighPass:
    """Streaming 2nd-order Butterworth high-pass (removes rumble/handling noise)."""

    def __init__(self, cutoff_hz: float, sample_rate: int) -> None:
        self.sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32)


ENVELOPE_BLOCKS = 200  # 10 s of 50 ms blocks
SPEECH_WINDOW = 120  # 6 s
PAUSE_MIN, PAUSE_MAX = 0.15, 0.80  # measured: real sermon speech 0.31-0.65 (p10-p90); music/singing ~0-0.08
BEAT_MAX = 0.72  # envelope autocorrelation at 0.2-1.5 s: speech p90 0.63, drums 70-140 bpm >= 0.77
SAME_SIGNAL_R = 0.8


def _speech_like(e: np.ndarray) -> bool:
    if float(np.max(e)) < -60.0:
        return False  # silent
    e = np.maximum(e, np.percentile(e, 95) - 40)
    pause = float(np.mean(e < np.percentile(e, 90) - 15))
    if not PAUSE_MIN <= pause <= PAUSE_MAX:
        return False
    d = e - e.mean()
    norm = float(np.sqrt((d * d).sum()))
    if norm < 1e-6:
        return False
    d = d / norm
    beat = max(float((d[:-k] * d[k:]).sum()) for k in range(4, 31))
    return beat < BEAT_MAX


class ActivityTracker:
    """Ranks channels by recent signal activity relative to each channel's noise floor.

    This finds channels *carrying signal*; it cannot know which physical
    microphone is the pastor's. The UI always asks the operator to confirm.
    """

    def __init__(self, channels: int, history_blocks: int = 50, margin_db: float = 12.0) -> None:
        self.channels = channels
        self.margin_db = margin_db
        self.noise_floor = np.full(channels, -60.0)
        self.history: deque[np.ndarray] = deque(maxlen=history_blocks)
        self.last_rms = np.full(channels, SILENCE_DBFS)
        self.envelope: deque[np.ndarray] = deque(maxlen=ENVELOPE_BLOCKS)  # rms dB per block, ~10 s at 50 ms

    def update(self, levels: list[ChannelLevel]) -> None:
        rms = np.array([lv.rms_dbfs for lv in levels])
        # noise floor: falls fast, rises slowly (minimum tracking)
        self.noise_floor = np.where(rms < self.noise_floor, rms, self.noise_floor + 0.05)
        self.noise_floor = np.maximum(self.noise_floor, -100.0)
        self.history.append((rms > self.noise_floor + self.margin_db) & (rms > -60.0))
        self.last_rms = rms
        self.envelope.append(rms)

    # ---- is it someone talking? (step 15; thresholds measured: docs/architecture/BENCHMARKS.md "Speech channel")
    def speech_scores(self) -> np.ndarray:
        """Per channel, 0..1: share of the last ~10 s (6 s windows, 1 s apart) that looks like SPEECH — pauses
        between phrases (15–80 % of the time well below the loud parts) and no steady beat. Sustained music and
        singing have almost no pauses; drums have a steady beat. Needs ~6 s of audio; 0 before that."""
        if len(self.envelope) < SPEECH_WINDOW:
            return np.zeros(self.channels)
        env = np.stack(self.envelope)  # blocks x channels
        starts = range(0, len(env) - SPEECH_WINDOW + 1, 20)
        hits = np.zeros(self.channels)
        n = 0
        for s in starts:
            w = env[s : s + SPEECH_WINDOW]
            n += 1
            for c in range(self.channels):
                hits[c] += _speech_like(w[:, c])
        return hits / max(n, 1)

    def level_db(self, c: int) -> float:
        """How loud this channel is when it is loud (90th percentile of the last ~10 s)."""
        if not self.envelope:
            return SILENCE_DBFS
        return float(np.percentile(np.stack(self.envelope)[:, c], 90))

    def same_signal(self, a: int, b: int) -> bool:
        """Two channels carry the same sound (e.g. a mic channel and the main mix that contains it)."""
        if len(self.envelope) < SPEECH_WINDOW:
            return False
        env = np.stack(self.envelope)
        x, y = env[:, a], env[:, b]
        if x.std() < 1 or y.std() < 1:
            return False
        return float(np.corrcoef(x, y)[0, 1]) > SAME_SIGNAL_R

    def suggestions(self, labels: dict[int, str]) -> list[ChannelActivitySuggestion]:
        if not self.history:
            return []
        score = np.mean(np.stack(self.history), axis=0)
        ranked = sorted(range(self.channels), key=lambda c: (score[c], self.last_rms[c]), reverse=True)
        return [
            ChannelActivitySuggestion(
                channel=c,
                label=labels.get(c, f"Input {c + 1}"),
                activity_score=round(float(score[c]), 2),
                rms_dbfs=round(float(self.last_rms[c]), 1),
            )
            for c in ranked
            if score[c] > 0.05
        ]


QUIET_WINDOW_BLOCKS = 200  # 10 s of 50 ms blocks
QUIET_MIN_BLOCKS = 60  # judge after 3 s


class RecognitionLevel:
    """What the recognizer will make of the signal (2026-11-18). A mixer recording with speech at about -60 dBFS RMS
    (peaks -40) showed "Signal present" (peak above the gate) while the recognizer, which gates on RMS, skipped all
    of it as silence: no text, no warning. Measured on the audio the recognizer gets (after processing):
    - speech: a recent block's RMS is above the speech gate;
    - too quiet: over the last 10 s something is there (peaks above the gate) but no block reached the gate."""

    def __init__(self, gate_dbfs: float) -> None:
        self.gate = gate_dbfs
        self.blocks: deque[tuple[float, float]] = deque(maxlen=QUIET_WINDOW_BLOCKS)  # (peak dB, rms dB)

    def update(self, x: np.ndarray) -> None:
        if len(x) == 0:
            return
        peak = to_dbfs(float(np.max(np.abs(x))))
        rms = to_dbfs(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))))
        self.blocks.append((peak, rms))

    @property
    def speech(self) -> bool:
        recent = list(self.blocks)[-4:]  # last ~0.2 s
        return any(r > self.gate for _, r in recent)

    @property
    def too_quiet(self) -> bool:
        if len(self.blocks) < QUIET_MIN_BLOCKS:
            return False
        return max(p for p, _ in self.blocks) > self.gate and max(r for _, r in self.blocks) <= self.gate
