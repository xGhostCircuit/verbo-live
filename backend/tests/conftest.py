from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from churchtranslate.asr.base import ASR_SAMPLE_RATE, RecognizedWord

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CT_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


class ScriptedAsr:
    """TEST FIXTURE — not a real recognizer.

    Returns words from a fixed script whose timing falls inside the audio window,
    like Whisper would. The last word near the window edge is returned
    truncated (as Whisper often does), to exercise stabilization.
    """

    name = "scripted"
    model = "fixture"

    def __init__(self, script: list[tuple[str, float, float]], offset_fn) -> None:
        self.script = script
        self.offset_fn = offset_fn
        self.calls = 0

    def load(self) -> None:
        pass

    def transcribe(self, audio: np.ndarray, prompt: str | None) -> list[RecognizedWord]:
        self.calls += 1
        off = self.offset_fn()
        win_end = off + len(audio) / ASR_SAMPLE_RATE
        out = []
        for text, s, e in self.script:
            if s >= off - 0.05 and e <= win_end + 0.01:
                out.append(RecognizedWord(text, max(0.0, s - off), e - off, 0.9))
            elif s >= off and s < win_end:  # partially heard word
                out.append(RecognizedWord(text[: max(1, len(text) // 2)], s - off, win_end - off, 0.3))
        return out


def speech_like_audio(script: list[tuple[str, float, float]], total_s: float) -> np.ndarray:
    """Noise bursts during scripted words, silence elsewhere."""
    rng = np.random.default_rng(0)
    x = np.zeros(int(total_s * ASR_SAMPLE_RATE), dtype=np.float32)
    for _t, s, e in script:
        a, b = int(s * ASR_SAMPLE_RATE), int(e * ASR_SAMPLE_RATE)
        x[a:b] = rng.normal(0, 0.1, b - a).astype(np.float32)
    return x


def make_script(text: str, start: float = 0.5, word_s: float = 0.35, gap_s: float = 0.05):
    t = start
    out = []
    for w in text.split():
        out.append((w, round(t, 3), round(t + word_s, 3)))
        t += word_s + gap_s
    return out


class FakeTranslator:
    """TEST FIXTURE — not a real translator. Returns a marked echo, can be told to fail."""

    name = "fake"
    model = "fixture"

    def __init__(self, fail_on: dict[str, int] | None = None, delay_s: float = 0.0) -> None:
        self.fail_on = fail_on or {}  # substring -> number of attempts that fail
        self.delay_s = delay_s
        self.calls: list[list[dict]] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def complete(self, messages, max_tokens=512):
        import asyncio  # noqa: PLC0415

        from churchtranslate.translation.providers import Completion, TranslatorError  # noqa: PLC0415

        self.calls.append(messages)
        current = messages[-1]["content"].rsplit("CURRENT segment to translate:\n", 1)[-1]
        for key, n in list(self.fail_on.items()):
            if key in current and n > 0:
                self.fail_on[key] = n - 1
                raise TranslatorError("simulated failure")
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return Completion(f"RU[{current}]", f"RU[{current}]", 1.0, 2.0, 3, 10.0, 0.1, "stop")
