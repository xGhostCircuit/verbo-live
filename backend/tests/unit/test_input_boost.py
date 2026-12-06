"""Per-device input boost (owner 2026-11-29). Synthetic signals only (not real results)."""

import numpy as np

from churchtranslate.audio.boost import InputBoost

SR = 48_000


def blocks(level: float, n: int) -> list[np.ndarray]:
    t = np.arange(2400) / SR
    s = (level * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return [np.stack([s, s], axis=1)] * n


def test_no_boost_returns_the_same_array() -> None:
    x = blocks(0.1, 1)[0]
    assert InputBoost(SR).process(x, 0.0) is x


def test_quiet_feed_is_raised_by_the_set_amount() -> None:
    x = blocks(0.001, 1)[0]
    y = InputBoost(SR).process(x, 40.0)
    assert np.allclose(y, x * 100, rtol=1e-3)


def test_loud_feed_never_clips_and_boost_returns_slowly() -> None:
    b = InputBoost(SR)
    b.process(blocks(0.001, 1)[0], 40.0)
    for x in blocks(0.5, 5):  # mixer turned up
        assert float(np.max(np.abs(b.process(x, 40.0)))) <= 0.81
    assert b.gain_db is not None and b.gain_db < 5
    for x in blocks(0.001, 20):  # 1 s later: not jumping back
        b.process(x, 40.0)
    assert b.gain_db < 9
    for x in blocks(0.001, 300):
        b.process(x, 40.0)
    assert b.gain_db == 40.0


def test_feed_already_at_full_level_is_never_turned_down() -> None:
    x = blocks(0.95, 1)[0]
    assert np.allclose(InputBoost(SR).process(x, 40.0), x)
