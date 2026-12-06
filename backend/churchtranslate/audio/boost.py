"""Fixed boost for ONE input device whose feed is far too quiet (owner 2026-11-29: USB mixer "USB Audio CODEC", music at
about -65 dBFS, and macOS offers no input level for it). Applied to every channel before the meters, the speech finder
and recognition. If the mixer is turned up later, the boost gives way by itself instead of distorting."""

from __future__ import annotations

import numpy as np

CEILING = 0.8  # peak the boosted signal may reach (about -2 dBFS)
RELEASE_DB_S = 3.0  # how fast the boost comes back after a loud moment


class InputBoost:
    def __init__(self, sample_rate: int) -> None:
        self.rate = sample_rate
        self.gain_db: float | None = None

    def process(self, x: np.ndarray, boost_db: float) -> np.ndarray:
        """x: frames x channels, float. boost_db <= 0: the very same array comes back."""
        if boost_db <= 0.0:
            self.gain_db = None
            return x
        if len(x) == 0:
            return x
        peak = float(np.max(np.abs(x)))
        fits = 20 * np.log10(CEILING / peak) if peak > 1e-9 else boost_db
        limit = max(0.0, min(boost_db, fits))
        before = limit if self.gain_db is None else self.gain_db
        after = min(limit, before + RELEASE_DB_S * len(x) / self.rate)
        start = min(before, limit)  # a sudden loud block must not clip: turn down at once, come back slowly
        self.gain_db = after
        g = np.linspace(10 ** (start / 20), 10 ** (after / 20), len(x), dtype=np.float32)[:, None]
        return np.clip(x.astype(np.float32) * g, -1.0, 1.0)
