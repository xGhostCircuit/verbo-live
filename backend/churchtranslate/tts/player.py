"""Audio output for the Russian voice.

`play()` blocks until the clip finished or `stop()` was called, so it runs in
the player's own thread (never on the event loop).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

log = logging.getLogger(__name__)


class Player(Protocol):
    def play(self, audio: np.ndarray, sample_rate: int, volume: float) -> bool:
        """Play to the end. Returns False if interrupted by stop(); raises if the clip could not be played."""
        ...

    def stop(self) -> None: ...


PEAK_CEILING_DBFS = -3.0  # headroom: the voice never reaches the digital maximum (no clipping, no speaker distortion)
OUTPUT_LATENCY_S = 0.1  # speaker buffer: PortAudio's default (18 ms on a Mac) ran dry while the engine was busy
FADE_S = 0.005  # 5 ms in and out: no click when a sentence starts or ends


def for_speaker(audio: np.ndarray, sample_rate: int, volume: float) -> np.ndarray:
    """What is sent to the speaker (owner 2026-11-14: clicking on loud sentences). Voices come out with peaks near
    0 dBFS (Silero: -0.4 dBFS measured) and a sentence's emphasis gain could push them over, where they were cut
    off. Here: no DC offset, the whole sentence turned down if its loudest point is above the ceiling (never cut),
    a short fade at both ends, then the volume setting."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    a = a - float(np.mean(a))
    peak = float(np.max(np.abs(a)))
    ceiling = 10 ** (PEAK_CEILING_DBFS / 20)
    if peak > ceiling:
        a = a * (ceiling / peak)
    n = min(int(sample_rate * FADE_S), a.size // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        a[:n] *= ramp
        a[-n:] *= ramp[::-1]
    return (a * volume).astype(np.float32)


def to_device_rate(audio: np.ndarray, sample_rate: int, device_rate: int | None) -> tuple[np.ndarray, int]:
    """Resample a voice to the output device's own rate (owner 2026-11-18: the English voice crackled, the Russian
    one did not). Kokoro makes 24 kHz, the Mac speakers run at 48 kHz; a 24 kHz stream made CoreAudio convert inside
    tiny real-time buffers while recognition and translation kept the process busy, and that crackled. Silero is
    already 48 kHz, so it passes through untouched."""
    if not device_rate or device_rate == sample_rate or audio.size == 0:
        return audio, sample_rate
    import soxr  # noqa: PLC0415

    return soxr.resample(audio, sample_rate, device_rate, quality="VHQ").astype(np.float32), device_rate


def device_rate(sd: object, device_index: int | None) -> int | None:
    """The output device's own sample rate, or None if PortAudio cannot say (then the clip plays at its rate)."""
    try:
        query: Any = getattr(sd, "query_devices")  # noqa: B009 - a fake sounddevice in tests may not have it
        info = query(device_index, "output") if device_index is not None else query(kind="output")
        return int(info["default_samplerate"])
    except Exception:  # noqa: BLE001 - unknown device rate only means no resampling
        return None


def check_tone(sample_rate: int = 48000) -> np.ndarray:
    """Audio output > Play test sound: three soft rising notes (about 1.5 s, -18 dBFS), easy to hear on a receiver."""
    n = int(sample_rate * 0.5)
    t = np.arange(n) / sample_rate
    env = np.minimum(1.0, np.minimum(t / 0.02, (0.5 - t) / 0.15))
    return np.concatenate([0.125 * env * np.sin(2 * np.pi * f * t) for f in (440.0, 554.4, 659.3)]).astype(np.float32)


class PlaybackFailed(RuntimeError):
    """The sentence could not be played to the end (the output stream kept closing). Reported as NOT_SPOKEN."""


class SoundDevicePlayer:
    """Plays through PortAudio on the chosen output (None = system default).

    If the output stream ends before the clip does without stop() (output device glitch or unplug), playback
    continues from where it stopped in a new stream; after `max_reopens` it raises PlaybackFailed, so a cut
    sentence is never reported as spoken."""

    max_reopens = 3

    def __init__(self, device_index: int | None = None) -> None:
        self.device_index = device_index
        self._stop = threading.Event()

    def play(self, audio: np.ndarray, sample_rate: int, volume: float) -> bool:
        import sounddevice as sd  # noqa: PLC0415 - PortAudio loads only when the voice is used

        from churchtranslate.audio.devices import PORTAUDIO  # noqa: PLC0415

        self._stop.clear()
        with PORTAUDIO.lock:
            native = device_rate(sd, self.device_index)
        audio, sample_rate = to_device_rate(np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate, native)
        data = np.ascontiguousarray(for_speaker(audio, sample_rate, volume).reshape(-1, 1))
        pos = 0
        underflows = 0

        def callback(out: np.ndarray, frames: int, _t: object, status: object) -> None:
            nonlocal pos, underflows
            if getattr(status, "output_underflow", False):
                underflows += 1  # the speaker ran out of audio for a moment: heard as a crackle
            if self._stop.is_set():
                out.fill(0)
                raise sd.CallbackStop
            chunk = data[pos : pos + frames]
            out[: len(chunk)] = chunk
            out[len(chunk) :] = 0
            pos += frames
            if pos >= len(data):
                raise sd.CallbackStop

        for _attempt in range(self.max_reopens + 1):
            done = threading.Event()
            with PORTAUDIO.lock:  # never while PortAudio is being re-initialized (device refresh)
                stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32",
                                         device=self.device_index, callback=callback, latency=OUTPUT_LATENCY_S,
                                         finished_callback=done.set)  # fmt: skip
                PORTAUDIO.outputs_open += 1
            try:
                stream.start()
                while not done.wait(0.05):
                    if self._stop.is_set():
                        break
                done.wait(0.5)
            finally:
                try:
                    stream.close()
                finally:
                    with PORTAUDIO.lock:
                        PORTAUDIO.outputs_open -= 1
            if underflows:
                log.warning("Voice output ran short %d times in one sentence (heard as crackling)", underflows)
                underflows = 0
            if self._stop.is_set():
                return False
            if pos >= len(data):
                return True
            log.warning("Voice output ended early at %.1f of %.1f s; continuing the sentence",
                        pos / sample_rate, len(data) / sample_rate)  # fmt: skip
        raise PlaybackFailed(f"The speaker output kept stopping ({self.max_reopens + 1} tries).")

    def stop(self) -> None:
        self._stop.set()


class ClockPlayer:
    """TEST/HEADLESS ONLY: produces no sound, waits for the clip duration × `speed` so timing logic can be
    exercised. Never presented as real playback (rule 4)."""

    def __init__(self, speed: float = 0.0) -> None:
        self.speed = speed
        self.played: list[float] = []
        self._stop = threading.Event()

    def play(self, audio: np.ndarray, sample_rate: int, volume: float) -> bool:
        self._stop.clear()
        end = time.monotonic() + len(audio) / sample_rate * self.speed
        while time.monotonic() < end:
            if self._stop.wait(0.005):
                return False
        if self._stop.is_set():
            return False
        self.played.append(len(audio) / sample_rate)
        return True

    def stop(self) -> None:
        self._stop.set()


class RoutedPlayer:
    """The live voice output (owner 2026-11-18): "when I click Start session, sound should play only from the phones
    or the chosen output; the computer needs to stay silent. A button if I want to hear it through the computer
    speakers, otherwise muted."

    Plays to the sound system output (if there is one) and, while `listen_here()` is on, also to this computer's
    speakers. With neither, a silent clock keeps the real timeline, so phones, highlighting and catch-up stay in
    time. The button takes effect from the next sentence; turning it off also silences the current one."""

    def __init__(self, make: Callable[[int | None], Player], system: int | None, computer: int | None,
                 listen_here: Callable[[], bool]) -> None:  # fmt: skip
        self.make, self.system, self.computer, self.listen_here = make, system, computer, listen_here
        self._players: dict[int, Player] = {}
        self._clock = ClockPlayer(speed=1.0)
        self._side: Player | None = None

    def _player(self, index: int) -> Player:
        if index not in self._players:
            self._players[index] = self.make(index)
        return self._players[index]

    def targets(self) -> list[int]:
        out = [] if self.system is None else [self.system]
        if self.listen_here() and self.computer is not None and self.computer not in out:
            out.append(self.computer)
        return out

    def play(self, audio: np.ndarray, sample_rate: int, volume: float) -> bool:
        targets = self.targets()
        if not targets:
            return self._clock.play(audio, sample_rate, volume)
        if len(targets) == 1 and targets[0] == self.system:
            return self._player(targets[0]).play(audio, sample_rate, volume)
        if len(targets) == 1:  # only this computer: its sound may be turned off mid-sentence; the clock keeps time
            side = self._player(targets[0])
            self._side = side
            t = threading.Thread(target=self._quiet, args=(side, audio, sample_rate, volume), daemon=True)
            t.start()
            try:
                return self._clock.play(audio, sample_rate, volume)
            finally:
                if self._side is side:
                    side.stop()
                t.join(1.0)
                self._side = None
        main, side = self._player(targets[0]), self._player(targets[1])
        self._side = side
        t = threading.Thread(target=self._quiet, args=(side, audio, sample_rate, volume), daemon=True)
        t.start()
        try:
            return main.play(audio, sample_rate, volume)
        finally:
            side.stop()
            t.join(1.0)
            self._side = None

    @staticmethod
    def _quiet(player: Player, audio: np.ndarray, sample_rate: int, volume: float) -> None:
        try:
            player.play(audio, sample_rate, volume)
        except Exception:
            log.warning("Could not play the voice on this computer's speakers", exc_info=True)

    def silence_computer(self) -> None:
        """The operator turned "Hear on this computer" off: stop the current sentence there now."""
        side = self._side
        if side is not None:
            self._side = None
            side.stop()

    def stop(self) -> None:
        self._clock.stop()
        for p in self._players.values():
            p.stop()
