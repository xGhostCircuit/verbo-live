"""Song hint, suggest only (owner 2026-12-06). Rules from the 11-22/11-29 services; classifier scores are typed in
here (TEST FIXTURES, no audio)."""

import sys

import pytest

from churchtranslate.audio.song_watch import SongState, SongWatch, helper_path


def run(state, rows):
    return [state.update(*r) for r in rows]


def test_four_musical_seconds_make_a_song_and_two_speech_seconds_end_it():
    s = SongState()
    sung = (0.02, 0.6, 0.1, 0.8)
    assert run(s, [sung] * 3) == [None] * 3 and not s.song  # 3 s is not enough (a hymn line quoted in a sermon)
    assert s.update(*sung) is True
    talk = (0.9, 0.0, 0.0, 0.1)
    assert s.update(*talk) is None and s.song
    assert s.update(*talk) is False and not s.song


def test_speech_over_music_is_not_a_song():
    s = SongState()  # the pastor talking while the piano plays (communion): speech stays above 0.1
    assert run(s, [(0.5, 0.1, 0.0, 0.6)] * 20) == [None] * 20


def test_someone_speaking_over_soft_piano_after_a_song_is_speech():
    s = SongState()  # owner 2026-12-20: with auto-mute, a prayer or a call over the piano must not stay muted
    run(s, [(0.0, 0.7, 0.2, 0.9)] * 4)
    assert run(s, [(0.6, 0.1, 0.0, 0.8)] * 2) == [None, False] and not s.song


def test_a_cough_inside_a_song_does_not_end_it():
    s = SongState()
    run(s, [(0.0, 0.7, 0.2, 0.9)] * 4)
    assert run(s, [(0.8, 0.0, 0.0, 0.1), (0.0, 0.7, 0.2, 0.9), (0.8, 0.0, 0.0, 0.1)]) == [None] * 3 and s.song


@pytest.mark.skipif(sys.platform != "darwin" or helper_path() is None, reason="macOS sound classifier only")
def test_the_helper_runs_and_stops_cleanly():
    w = SongWatch(lambda *_: None)
    assert w.start()
    import numpy as np  # noqa: PLC0415

    w.feed(np.zeros(16000, dtype=np.float32))
    w.stop()
    w.feed(np.zeros(1600, dtype=np.float32))  # after stop: ignored, never raises
