"""Russian voice output vs. PortAudio device refresh (bug seen live 2026-11-13).

The device check re-initialized PortAudio every 3 s while the voice was playing (it only counted input streams).
That closed the voice stream mid-sentence; the player took it as "finished" and went on to the next sentence,
so 8 of 10 sentences were cut and still reported as spoken. Uses a FAKE sounddevice (no real audio).
"""

import asyncio
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from churchtranslate.audio import devices
from churchtranslate.audio.devices import PORTAUDIO, DeviceRegistry
from churchtranslate.contracts import SpeechStatus, ThoughtTranslation, TranslationStatus
from churchtranslate.settings.schema import SpeechSettings
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import PlaybackFailed, SoundDevicePlayer, device_rate, for_speaker, to_device_rate
from churchtranslate.tts.service import SpeechService


class CallbackStop(Exception):  # mirrors sounddevice.CallbackStop
    pass


def fake_sounddevice(cuts: list[int]) -> tuple[types.ModuleType, list[np.ndarray]]:
    """OutputStream that plays in 100-frame blocks. Each entry in `cuts` closes one stream from outside after that
    many frames (what Pa_Terminate did), without the callback having finished."""
    played: list[np.ndarray] = []

    class OutputStream:
        def __init__(self, *, callback, finished_callback, **_kw):
            self.callback, self.finished = callback, finished_callback
            self.cut = cuts.pop(0) if cuts else None
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._closed = threading.Event()

        def start(self):
            self._thread.start()

        def _run(self):
            frames = 0
            while not self._closed.is_set():
                if self.cut is not None and frames >= self.cut:
                    break  # closed from outside
                out = np.zeros((100, 1), dtype=np.float32)
                try:
                    self.callback(out, 100, None, None)
                except CallbackStop:
                    played.append(out.copy())
                    break
                played.append(out.copy())
                frames += 100
            self.finished()

        def close(self):
            self._closed.set()
            self._thread.join(2)

    mod = types.ModuleType("sounddevice")
    mod.OutputStream = OutputStream  # type: ignore[attr-defined]
    mod.CallbackStop = CallbackStop  # type: ignore[attr-defined]
    return mod, played


def clip(n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.float32) / n


def test_voice_continues_where_the_output_was_cut_and_plays_every_sample(monkeypatch):
    mod, played = fake_sounddevice(cuts=[300])
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    audio = clip(1000)
    assert SoundDevicePlayer().play(audio, 16000, 1.0) is True
    got = np.concatenate(played).ravel()
    assert np.array_equal(got[:1000], for_speaker(audio, 16000, 1.0))  # nothing skipped, nothing repeated
    assert PORTAUDIO.outputs_open == 0


def test_voice_that_cannot_be_played_raises_instead_of_reporting_spoken(monkeypatch):
    mod, _ = fake_sounddevice(cuts=[0] * 10)
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    with pytest.raises(PlaybackFailed):
        SoundDevicePlayer().play(clip(1000), 16000, 1.0)
    assert PORTAUDIO.outputs_open == 0


def test_device_refresh_never_reinitializes_portaudio_while_the_voice_plays(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(devices.sd, "_terminate", lambda: calls.append("terminate"))
    monkeypatch.setattr(devices.sd, "_initialize", lambda: calls.append("initialize"))
    monkeypatch.setattr(devices, "enumerate_input_devices", lambda _probe: [])
    monkeypatch.setattr(devices, "diff_devices", lambda _old, _new: [])
    reg = DeviceRegistry()
    reg._devices = {"x": MagicMock()}  # noqa: SLF001 - a previous scan exists, so refresh would re-init
    with PORTAUDIO.lock:
        PORTAUDIO.outputs_open += 1
    try:
        assert reg.refresh(False) is None
        assert calls == []
    finally:
        with PORTAUDIO.lock:
            PORTAUDIO.outputs_open -= 1
    assert reg.refresh(False) is not None  # nothing open any more: the scan runs
    assert calls == ["terminate", "initialize"]


def test_reading_devices_never_waits_for_a_running_scan(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_scan(_probe):
        started.set()
        release.wait(5)
        return []

    monkeypatch.setattr(devices, "enumerate_input_devices", slow_scan)
    reg = DeviceRegistry()
    t = threading.Thread(target=reg.refresh, args=(False,))
    t.start()
    try:
        assert started.wait(2)
        t0 = time.monotonic()
        reg.devices()
        reg.get("missing")
        assert time.monotonic() - t0 < 0.1  # the event loop calls these; they must not block
    finally:
        release.set()
        t.join(5)


class FailingPlayer:
    def __init__(self, fail_on_call: int) -> None:
        self.calls, self.fail_on_call = 0, fail_on_call

    def play(self, audio, sample_rate, volume) -> bool:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise PlaybackFailed("The speaker output kept stopping (4 tries).")
        return True

    def stop(self) -> None:
        pass


async def test_sentence_the_speaker_could_not_play_is_shown_as_not_spoken_and_the_next_one_plays():
    events = []

    async def emit(seg):
        events.append(seg.model_copy())

    svc = SpeechService(ToneEngine(), SpeechSettings(enabled=True), emit, FailingPlayer(fail_on_call=1))
    await svc.start()
    for i, ru in enumerate(["Первая фраза.", "Вторая фраза."]):
        await svc.submit(ThoughtTranslation(session_id="s", sequence=i, source_segment_ids=[f"seg{i}"], start_s=0,
                                            end_s=0, en_text=f"english {i}", ru_text=ru,
                                            status=TranslationStatus.TRANSLATED))  # fmt: skip
    await svc.idle()
    final = {e.sequence: e for e in events if e.status in (SpeechStatus.SPOKEN, SpeechStatus.NOT_SPOKEN)}
    assert final[0].status == SpeechStatus.NOT_SPOKEN and "speaker" in (final[0].reason or "")
    assert final[1].status == SpeechStatus.SPOKEN
    assert (svc.spoken, svc.not_spoken) == (1, 1)
    await svc.close()
    await asyncio.sleep(0)


def test_english_voice_is_resampled_to_the_speaker_rate_and_russian_passes_through(monkeypatch):
    """Owner 2026-11-18: the English voice (Kokoro, 24 kHz) crackled on 48 kHz Mac speakers; Silero (48 kHz) did not.
    The player now sends every voice at the device's own rate."""
    mod, played = fake_sounddevice(cuts=[])
    rates: list[int] = []
    real = mod.OutputStream

    def stream(**kw):
        rates.append(kw["samplerate"])
        return real(**kw)

    mod.OutputStream = stream  # type: ignore[attr-defined]
    mod.query_devices = lambda *_a, **_k: {"default_samplerate": 48000.0}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    t = np.arange(24000) / 24000
    kokoro = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # 1 s at 24 kHz
    assert SoundDevicePlayer().play(kokoro, 24000, 1.0) is True
    got = np.concatenate(played).ravel()
    assert rates == [48000]
    assert abs(len(np.trim_zeros(got, "b")) - 48000) < 200  # same 1 s, twice the samples
    assert float(np.max(np.abs(np.diff(got)))) < 0.05  # smooth 440 Hz tone: no jumps (clicks) added
    played.clear()
    silero = clip(4800)  # already 48 kHz: played sample for sample, as before
    assert SoundDevicePlayer().play(silero, 48000, 1.0) is True
    assert rates == [48000, 48000]
    assert np.array_equal(np.concatenate(played).ravel()[:4800], for_speaker(silero, 48000, 1.0))


def test_unknown_device_rate_plays_the_clip_at_its_own_rate():
    a = clip(100)
    assert to_device_rate(a, 24000, None) == (a, 24000)
    assert device_rate(types.ModuleType("sounddevice"), None) is None
