"""Speech-recognition provider interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

ASR_SAMPLE_RATE = 16_000


@dataclass(slots=True)
class RecognizedWord:
    text: str  # as emitted by the model, including attached punctuation
    start: float  # seconds relative to the audio passed in
    end: float
    probability: float | None


class AsrProvider(Protocol):
    name: str
    model: str

    def load(self) -> None:
        """Load weights. Called once, off the event loop."""

    def transcribe(self, audio: np.ndarray, prompt: str | None) -> list[RecognizedWord]:
        """Transcribe 16 kHz mono float32 audio with word timestamps. Blocking."""
        ...
