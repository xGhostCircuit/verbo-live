"""Solo / monitor (step 15, A7): hear one input channel, or exactly what goes to speech recognition, on this
computer's headphones. For checking which mixer channel is the pastor and how it sounds.

Use headphones: on the church speakers the pastor's microphone would come back into itself (feedback).
Keeps at most ~0.3 s buffered, so what you hear is close to live; if the output stalls the oldest sound is
dropped, never the input (speech recognition is not affected by anything here).
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from churchtranslate.audio.devices import PORTAUDIO

MAX_BUFFER_S = 0.3


def _open_stream(sample_rate: int, callback: Callable[..., None]) -> Any:
    import sounddevice as sd  # noqa: PLC0415

    return sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback)


class ChannelListener:
    """`channel` = input channel index (0-based), or None = the routed signal that goes to recognition."""

    def __init__(self, sample_rate: int, channel: int | None, volume: float = 1.0,
                 opener: Callable[[int, Callable[..., None]], Any] | None = None) -> None:  # fmt: skip
        self.sample_rate, self.channel = sample_rate, channel
        self.volume = float(np.clip(volume, 0.0, 2.0))
        self._opener = opener
        self._chunks: deque[np.ndarray] = deque()
        self._buffered = 0
        self._lock = threading.Lock()
        self._stream: Any = None
        self.dropped = 0

    def start(self) -> None:
        with PORTAUDIO.lock:
            self._stream = (self._opener or _open_stream)(self.sample_rate, self._callback)
            PORTAUDIO.outputs_open += 1
        try:
            self._stream.start()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.close()
        finally:
            with PORTAUDIO.lock:
                PORTAUDIO.outputs_open -= 1

    def feed(self, block: np.ndarray, routed: np.ndarray) -> None:
        """`block`: the device frame (frames × channels); `routed`: the mono signal sent to recognition."""
        if self.channel is None:
            x = routed
        elif self.channel < block.shape[1]:
            x = block[:, self.channel]
        else:
            return
        x = np.ascontiguousarray(x * self.volume, dtype=np.float32)
        with self._lock:
            self._chunks.append(x)
            self._buffered += len(x)
            limit = int(MAX_BUFFER_S * self.sample_rate)
            while self._buffered > limit and len(self._chunks) > 1:
                self._buffered -= len(self._chunks.popleft())
                self.dropped += 1

    def _callback(self, out: np.ndarray, frames: int, _t: object, _status: object) -> None:
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                c = self._chunks[0]
                n = min(frames - filled, len(c))
                out[filled : filled + n, 0] = c[:n]
                filled += n
                self._buffered -= n
                if n == len(c):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = c[n:]
        out[filled:] = 0  # nothing arrived yet: silence, never old sound
