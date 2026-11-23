"""Owner 2026-11-14: clicking/crackling from the voice. The speaker gets headroom, no clipping, soft edges."""

import io

import numpy as np
import soundfile as sf

from churchtranslate.listener.hub import encode_mp3
from churchtranslate.tts.player import PEAK_CEILING_DBFS, for_speaker

SR = 48000


def _tone(seconds=0.5, amp=0.95, f=220):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_a_loud_sentence_is_turned_down_below_the_ceiling_not_cut_off():
    loud = _tone(amp=1.3)  # an emphasis gain pushed it over full scale
    out = for_speaker(loud, SR, 1.0)
    assert 20 * np.log10(np.max(np.abs(out))) <= PEAK_CEILING_DBFS + 0.01
    mid = slice(SR // 10, SR // 10 + 2000)
    assert np.allclose(out[mid] / np.max(np.abs(out)), loud[mid] / np.max(np.abs(loud)), atol=1e-4)  # same shape


def test_a_normal_sentence_is_not_changed_except_its_edges():
    quiet = _tone(amp=0.3)
    out = for_speaker(quiet, SR, 1.0)
    mid = slice(SR // 10, SR // 10 + 2000)
    assert np.allclose(out[mid], quiet[mid] - np.mean(quiet), atol=1e-6)


def test_every_sentence_starts_and_ends_at_silence():
    a = np.full(SR // 2, 0.4, dtype=np.float32) + _tone(amp=0.2)  # starts mid-wave, with a DC offset
    out = for_speaker(a, SR, 1.0)
    assert abs(out[0]) < 1e-6 and abs(out[-1]) < 1e-3
    assert np.max(np.abs(np.diff(out))) < 0.05  # no jump anywhere (a click)


def test_volume_still_applies_and_silence_stays_silent():
    assert np.max(np.abs(for_speaker(_tone(amp=0.3), SR, 0.5))) < 0.16
    assert for_speaker(np.zeros(0, dtype=np.float32), SR, 1.0).size == 0


def test_phones_get_the_same_headroom():
    data, _sr = sf.read(io.BytesIO(encode_mp3(_tone(seconds=1.0, amp=1.4), SR)), dtype="float32")
    assert 20 * np.log10(np.max(np.abs(data))) < -1.0  # well below full scale even after MP3 coding
