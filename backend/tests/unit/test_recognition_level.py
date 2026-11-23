"""Level meter vs. the recognizer's speech gate (2026-11-18): a mixer recording with speech at about -60 dBFS RMS
(peaks about -40) showed "Signal present" while recognition skipped all of it as silence."""

import numpy as np

from churchtranslate.audio.routing import RecognitionLevel


def tone(db_rms: float, n: int = 800) -> np.ndarray:
    t = np.arange(n) / 16000
    return (np.sqrt(2) * 10 ** (db_rms / 20) * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def speechy(db_rms: float) -> np.ndarray:
    x = tone(db_rms)
    x[::97] *= 8  # sharp peaks, like consonants: peaks ~18 dB above the RMS
    return x


def test_quiet_speech_is_reported_too_quiet_not_present():
    m = RecognitionLevel(-50.0)
    for _ in range(100):
        m.update(speechy(-60.0))
    assert not m.speech and m.too_quiet


def test_normal_speech_and_true_silence_are_not_too_quiet():
    loud = RecognitionLevel(-50.0)
    for _ in range(100):
        loud.update(speechy(-25.0))
    assert loud.speech and not loud.too_quiet
    silent = RecognitionLevel(-50.0)
    for _ in range(100):
        silent.update(tone(-85.0))
    assert not silent.speech and not silent.too_quiet


def test_too_quiet_waits_for_a_few_seconds_of_audio():
    m = RecognitionLevel(-50.0)
    for _ in range(10):
        m.update(speechy(-60.0))
    assert not m.too_quiet
