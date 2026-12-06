"""Optional speech clean-up before recognition (step 15, A10): noise suppression and automatic gain.

Both are OFF by default: the sermon tests and benchmarks were measured without them, and recognition models are
trained on ordinary, slightly noisy speech. Turn them on for a hissing/humming feed or a mixer send that is far too
quiet or changes level a lot. Both run on the 16 kHz mono signal that goes to speech recognition only; the meters,
the recording and the channel finder still see the original sound.
"""

from __future__ import annotations

from collections import deque

import numpy as np

RATE = 16_000


class NoiseSuppressor:
    """Streaming spectral noise reduction (Wiener-style gain per frequency, gentle on purpose).

    The noise is learned continuously: per frequency, the quietest level of the last few seconds (minimum
    tracking, falls fast, rises slowly). Steady noise (hiss, hum, fans, air conditioning) is reduced by up to
    `max_reduction_db`; speech, which comes and goes, is kept. The gain never goes below the floor, so words are
    never cut out, only noise turned down. Adds 16 ms delay.
    """

    def __init__(self, max_reduction_db: float = 12.0, n_fft: int = 512) -> None:
        self.n, self.hop = n_fft, n_fft // 2
        self.window = np.sqrt(np.hanning(n_fft + 1)[:-1]).astype(np.float32)  # sqrt-Hann: perfect overlap-add
        self.floor = float(10 ** (-max_reduction_db / 20))
        bins = n_fft // 2 + 1
        self.noise = np.full(bins, np.nan)
        self.smooth = self.noise
        self.gain = np.ones(bins)
        self.tail = np.zeros(n_fft - self.hop, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.outbuf = np.zeros(n_fft, dtype=np.float32)
        self.rise = 10 ** (5.0 / 10 * self.hop / RATE)  # the noise estimate may rise 5 dB per second

    def process(self, x: np.ndarray) -> np.ndarray:
        """Returns the cleaned signal 256 samples late; over a stream, as many samples come out as went in."""
        buf = np.concatenate([self.pending, x.astype(np.float32, copy=False)])
        out: list[np.ndarray] = []
        s = 0
        while len(buf) - s >= self.hop:
            frame = np.concatenate([self.tail, buf[s : s + self.hop]])
            self.tail = frame[self.hop :]
            out.append(self._frame(frame))
            s += self.hop
        self.pending = buf[s:]
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def _frame(self, frame: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(frame * self.window)
        power = np.abs(spec) ** 2 + 1e-12
        if np.isnan(self.noise[0]):
            self.noise, self.smooth = power.copy(), power.copy()
        self.smooth = 0.8 * self.smooth + 0.2 * power  # ~80 ms average: the minimum of raw frames is far too low
        self.noise = np.where(self.smooth < self.noise, self.smooth, self.noise * self.rise)
        snr = np.maximum(power / (1.5 * self.noise) - 1.0, 0.0)  # 1.5: the minimum sits below the mean noise
        g = np.maximum(snr / (snr + 1.0), self.floor)
        self.gain = 0.6 * self.gain + 0.4 * g  # smooth over time: no "musical noise" chirps
        self.outbuf += np.fft.irfft(spec * self.gain, self.n).astype(np.float32) * self.window
        ready = self.outbuf[: self.hop].copy()
        self.outbuf[: self.n - self.hop] = self.outbuf[self.hop :]
        self.outbuf[self.n - self.hop :] = 0.0
        return ready


class AutoGain:
    """Slow automatic gain: brings speech to a steady level (about -23 dBFS loudness), never pumps.

    Gain changes only while someone is talking (louder than the speech gate) and only by small steps, so silence
    and pauses keep the last gain instead of being amplified. Range -6..+18 dB; a soft limiter keeps peaks below
    full scale."""

    def __init__(self, target_dbfs: float = -23.0, gate_dbfs: float = -50.0, max_gain_db: float = 18.0,
                 min_gain_db: float = -6.0, block: int = 800) -> None:  # fmt: skip
        self.target, self.gate = target_dbfs, gate_dbfs
        self.lo, self.hi = min_gain_db, max_gain_db
        self.block = block  # 50 ms
        self.gain_db = 0.0
        self.pending = np.zeros(0, dtype=np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.pending, x.astype(np.float32, copy=False)])
        n = len(buf) // self.block * self.block
        self.pending = buf[n:]
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, self.block):
            b = buf[s : s + self.block]
            rms = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
            level = 20 * np.log10(rms) if rms > 1e-9 else -120.0
            if level > self.gate:
                want = float(np.clip(self.target - level, self.lo, self.hi))
                step = 0.5 if want > self.gain_db else 1.5  # up slowly (10 dB/s), down faster (30 dB/s)
                self.gain_db += float(np.clip(want - self.gain_db, -step, step))
            y = b * float(10 ** (self.gain_db / 20))
            out[s : s + self.block] = np.tanh(y * 1.1) / np.tanh(1.1) if float(np.max(np.abs(y))) > 0.9 else y
        return out


class QuietBoost:
    """Raises a VERY quiet feed so the recognizers can hear it (owner 2026-11-19, Grace recording Untitled3: the
    pastor at about -55 dBFS at his loudest, ~40 dB below a normal feed; the local recognizer took it all for silence
    and OpenAI misheard it and left 8-24 s gaps). AutoGain cannot help there: it reacts only above the speech gate.

    Engages only when, over the last WINDOW_S, the loud parts (95th percentile of 100 ms levels) are below
    ENGAGE_DBFS AND rise at least SPEECH_RANGE_DB above the quiet parts (10th percentile): speech with pauses, not a
    steady hiss, so an empty room's noise is not turned into invented words. A normal feed is passed through
    unchanged (the very same array), so English -> Russian results do not change."""

    BLOCK = 1600  # 100 ms at 16 kHz
    WINDOW = 80  # 8 s of blocks
    MIN_BLOCKS = 10  # 1 s heard before the first decision
    ENGAGE_DBFS = -40.0
    SPEECH_RANGE_DB = 15.0
    TARGET_DBFS = -15.0  # the loud parts are brought to about here
    MAX_DB = 45.0
    UP_DB, DOWN_DB = 3.0, 3.0  # per 100 ms block

    def __init__(self) -> None:
        self.levels: deque[float] = deque(maxlen=self.WINDOW)
        self.gain_db = 0.0
        self._part = 0.0  # level energy of the block being filled
        self._n = 0

    def _want(self) -> float:
        if len(self.levels) < self.MIN_BLOCKS:
            return 0.0
        lv = np.array(self.levels)
        p95, p10 = float(np.percentile(lv, 95)), float(np.percentile(lv, 10))
        if p95 >= self.ENGAGE_DBFS or p95 - p10 < self.SPEECH_RANGE_DB or p95 < -90.0:
            return 0.0
        return float(np.clip(self.TARGET_DBFS - p95, 0.0, self.MAX_DB))

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        before = self.gain_db
        # measure (100 ms blocks, carried across calls)
        sq = x.astype(np.float64) ** 2
        i = 0
        while i < len(sq):
            take = min(self.BLOCK - self._n, len(sq) - i)
            self._part += float(sq[i : i + take].sum())
            self._n += take
            i += take
            if self._n == self.BLOCK:
                rms = (self._part / self.BLOCK) ** 0.5
                self.levels.append(20 * np.log10(rms) if rms > 1e-9 else -120.0)
                self._part, self._n = 0.0, 0
                want = self._want()
                self.gain_db += float(np.clip(want - self.gain_db, -self.DOWN_DB, self.UP_DB))
        if before == 0.0 and self.gain_db == 0.0:
            return x  # a normal feed: untouched
        g = np.linspace(10 ** (before / 20), 10 ** (self.gain_db / 20), len(x), dtype=np.float32)
        y = x.astype(np.float32) * g
        if float(np.max(np.abs(y))) > 0.9:
            y = (np.tanh(y * 1.1) / np.tanh(1.1)).astype(np.float32)
        return y


class SpeechCleanup:
    """Noise suppression then auto gain, either or both, on 16 kHz mono."""

    def __init__(self, noise_suppression: bool, auto_gain: bool, gate_dbfs: float) -> None:
        self.ns = NoiseSuppressor() if noise_suppression else None
        self.agc = AutoGain(gate_dbfs=gate_dbfs) if auto_gain else None

    @property
    def active(self) -> bool:
        return self.ns is not None or self.agc is not None

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.ns:
            x = self.ns.process(x)
        if self.agc:
            x = self.agc.process(x)
        return x
