"""Record what the real streaming recognizer produced, and when (step 12 benchmark input).

    python -m churchtranslate interp-trace sermon.wav --start 600 --minutes 12 --out trace.json

The trace holds, on the session audio clock: every recognizer pass (and whether speech was still pending), every
committed word, and every finalized sentence with the moment it was finalized. Timing policies are then replayed
over the same trace, so they are compared on identical recognizer output.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


async def record_trace(path: Path, start_s: float, minutes: float, provider_name: str | None = None,
                       model: str | None = None) -> dict[str, Any]:  # fmt: skip
    import soundfile as sf  # noqa: PLC0415

    from churchtranslate.asr.base import ASR_SAMPLE_RATE  # noqa: PLC0415
    from churchtranslate.asr.providers import build_provider  # noqa: PLC0415
    from churchtranslate.asr.streaming import StreamingTranscriber  # noqa: PLC0415
    from churchtranslate.contracts import FinalTranscriptSegment, TranscriptDelta  # noqa: PLC0415
    from churchtranslate.hardware.detect import default_asr, detect_hardware  # noqa: PLC0415
    from churchtranslate.settings.schema import AsrSettings  # noqa: PLC0415

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != ASR_SAMPLE_RATE:
        raise ValueError(f"expected a {ASR_SAMPLE_RATE} Hz file (see HANDOFF download recipe), got {sr}")
    mono = audio.mean(axis=1)
    a, b = int(start_s * sr), int((start_s + minutes * 60) * sr)
    mono = mono[a:b]
    if not provider_name or not model:
        provider_name, model = default_asr(detect_hardware())
    provider = build_provider(provider_name, model)
    provider.load()
    words: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    steps: list[tuple[float, bool]] = []
    tr: StreamingTranscriber | None = None

    async def on_delta(d: TranscriptDelta) -> None:
        assert tr is not None
        for w in d.committed:
            words.append({"at": round(tr.received_s, 3), "text": w.text, "start": w.start_s, "end": w.end_s})

    async def on_seg(s: FinalTranscriptSegment) -> None:
        assert tr is not None
        segments.append({"at": round(tr.received_s, 3), "segment": s.model_dump(mode="json")})

    tr = StreamingTranscriber(provider, AsrSettings(), "trace", -50.0, on_delta, on_seg, ThreadPoolExecutor(1))
    chunk = sr // 10
    t0 = time.perf_counter()
    for i in range(0, len(mono), chunk):
        tr.feed(np.ascontiguousarray(mono[i : i + chunk]))
        while tr.due():
            await tr.step()
            steps.append((round(tr.received_s, 3), bool(tr.stab.provisional or tr.segmenter.current)))
    await tr.finish()
    return {"file": path.name, "start_s": start_s, "minutes": minutes, "asr": {"provider": provider_name,
            "model": model}, "audio_s": round(tr.received_s, 2), "wall_s": round(time.perf_counter() - t0, 1),
            "steps": steps, "words": words, "segments": segments}  # fmt: skip
