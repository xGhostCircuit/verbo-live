"""Render a SpeechPlan with whatever the voice can really do (measured 2026-11-11, BENCHMARKS step 13):

- Silero: SSML per sentence — `<prosody rate>` for pace, `<prosody pitch="high">` on the stressed words (raises them
  ~2-3 semitones without changing length). `<emphasis>` is NOT used: it made the audio shorter. Pauses = silence
  between sentences. Loudness = gain.
- Qwen3-TTS CustomVoice (studio): a style instruction + speed per sentence; pauses and gain as above.
- Any other voice: pace, pauses and gain only (it cannot stress single words; recorded in the plan reasons).
The text spoken is always exactly `plan.sentences` — the approved translation with numbers written out.
"""

from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from churchtranslate.prosody.planner import SpeechPlan

DEFAULT_GAP_S = 0.12  # the gap every engine already leaves between sentences


def sentence_ssml(sentence: str, spans: list[tuple[int, int]], rate: float) -> str:
    out, pos = [], 0
    for a, b in sorted(spans):
        out += [escape(sentence[pos:a]), f'<prosody pitch="high">{escape(sentence[a:b])}</prosody>']
        pos = b
    body = "".join(out) + escape(sentence[pos:])
    if abs(rate - 1.0) > 0.004:
        body = f'<prosody rate="{round(rate * 100)}%">{body}</prosody>'
    return f"<speak>{body}</speak>"


def can_stress(engine: Any) -> bool:
    return bool(getattr(engine, "ssml", False))


def can_instruct(engine: Any) -> bool:
    return bool(getattr(engine, "instruct", False))


def render(engine: Any, plan: SpeechPlan, rate: float) -> tuple[np.ndarray, int]:
    """`rate` = the plan's pace already multiplied by catch-up."""
    chunks: list[np.ndarray] = []
    sr = 0
    for i, sentence in enumerate(plan.sentences):
        if can_stress(engine):
            spans = [(s.start, s.end) for s in plan.stress if s.sentence == i]
            audio, sr = engine.synthesize_ssml(sentence_ssml(sentence, spans, rate))
        elif plan.instruct and can_instruct(engine):
            audio, sr = engine.synthesize(sentence, rate, {"instruct": plan.instruct})
        else:
            audio, sr = engine.synthesize(sentence, rate)
        chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    pieces: list[np.ndarray] = []
    for i, c in enumerate(chunks):
        if i:
            gap = plan.breaks_s[i - 1] if i - 1 < len(plan.breaks_s) and plan.breaks_s[i - 1] > 0 else DEFAULT_GAP_S
            pieces.append(np.zeros(int(sr * gap), dtype=np.float32))
        pieces.append(c)
    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if plan.gain_db:
        audio = audio * (10 ** (plan.gain_db / 20))  # never cut off here: the player keeps headroom
    return audio, sr
