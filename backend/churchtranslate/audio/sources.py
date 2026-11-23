"""Audio sources: live device capture and deterministic file replay.

Both yield `AudioFrame`s on a sample-count timeline (no wall-clock drift), so
replaying a recording produces the same timestamps every run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import time
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd

from churchtranslate.audio.devices import PORTAUDIO, DeviceRegistry

log = logging.getLogger(__name__)


@dataclass(slots=True)
class AudioFrame:
    data: np.ndarray  # (frames, channels) float32
    start_sample: int
    sample_rate: int
    captured_monotonic: float


class DeviceLostError(RuntimeError):
    pass


class DeviceSource:
    """Captures every channel the device exposes; routing happens downstream."""

    def __init__(
        self,
        registry: DeviceRegistry,
        device_index: int,
        device_id: str,
        channels: int,
        sample_rate: int,
        block_ms: int = 50,
        queue_blocks: int = 200,
        watchdog_s: float = 2.0,
    ) -> None:
        self.registry = registry
        self.device_index = device_index
        self.device_id = device_id
        self.channels = channels
        self.sample_rate = sample_rate
        self.blocksize = int(sample_rate * block_ms / 1000)
        self.watchdog_s = watchdog_s
        self.dropped_blocks = 0
        self.overflows = 0
        self._queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=queue_blocks)
        self._samples = 0
        self._stream: sd.InputStream | None = None
        self._stopped = False

    def _callback(self, indata: np.ndarray, frames: int, _time: object, status: sd.CallbackFlags) -> None:
        if status.input_overflow:
            self.overflows += 1
        frame = AudioFrame(indata.copy(), self._samples, self.sample_rate, time.monotonic())
        self._samples += frames
        self._loop.call_soon_threadsafe(self._put, frame)

    def _put(self, frame: AudioFrame) -> None:
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            # Consumer is stalled. Counted and surfaced to the operator; never silent.
            self.dropped_blocks += 1

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        with PORTAUDIO.lock:  # never while PortAudio is being re-initialized (device refresh)
            self._stream = sd.InputStream(
                device=self.device_index,
                channels=self.channels,
                samplerate=self.sample_rate,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._callback,
            )
            self._stream.start()
            self.registry.streams_open += 1

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if self._stream is not None:
            with PORTAUDIO.lock:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    log.warning("Error closing stream", exc_info=True)
                self.registry.streams_open -= 1

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while not self._stopped:
            try:
                yield await asyncio.wait_for(self._queue.get(), timeout=self.watchdog_s)
            except TimeoutError:
                if self._stopped:
                    return
                raise DeviceLostError(
                    f"No audio from the input device for {self.watchdog_s:.0f}s (unplugged or powered off?)"
                ) from None


def _probe(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    s = json.loads(out.stdout)["streams"][0]
    return int(s["sample_rate"]), int(s["channels"])


class FileSource:
    """Replays a recording. realtime=True paces to the clock (live simulation);
    realtime=False runs as fast as consumers allow (deterministic tests/benchmarks)."""

    def __init__(self, path: Path, realtime: bool = True, block_ms: int = 50) -> None:
        self.path = Path(path)
        self.realtime = realtime
        self.block_ms = block_ms
        self.device_id = f"file:{self.path.name}"
        self.dropped_blocks = 0
        self._stopped = False
        if self.path.suffix.lower() == ".wav":
            with wave.open(str(self.path)) as w:
                self.sample_rate, self.channels = w.getframerate(), w.getnchannels()
                self._wav_width = w.getsampwidth()
            self._ffmpeg = False
        else:
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Replaying non-WAV files requires ffmpeg on PATH.")
            self.sample_rate, self.channels = _probe(self.path)
            self._ffmpeg = True

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stopped = True

    def _read_all(self) -> np.ndarray:
        if self._ffmpeg:
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(self.path), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                capture_output=True, check=True,
            ).stdout  # fmt: skip
            return np.frombuffer(raw, dtype=np.float32).reshape(-1, self.channels)
        with wave.open(str(self.path)) as w:
            raw = w.readframes(w.getnframes())
        if self._wav_width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif self._wav_width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width {self._wav_width}")
        return data.reshape(-1, self.channels)

    async def frames(self) -> AsyncIterator[AudioFrame]:
        data = await asyncio.to_thread(self._read_all)
        block = int(self.sample_rate * self.block_ms / 1000)
        t0 = time.monotonic()
        for start in range(0, len(data), block):
            if self._stopped:
                return
            if self.realtime:
                due = t0 + start / self.sample_rate
                delay = due - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            else:
                await asyncio.sleep(0)
            yield AudioFrame(data[start : start + block].copy(), start, self.sample_rate, time.monotonic())
