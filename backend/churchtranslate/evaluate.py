"""Streaming-integrity evaluation against a batch reference.

The batch reference is the same Whisper model run once over the whole file
(full context, no streaming). Differences between it and the streaming output
are therefore caused by the streaming pipeline itself: omitted passages,
duplicated passages, and word substitutions. This does NOT measure absolute
accuracy; that needs human-verified transcripts.

    churchtranslate evaluate sermon.wav --streaming run.json [--reference ref.json]
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

MIN_PASSAGE = 4  # words; shorter differences are usually wording variants


def words_of(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


@dataclass
class Passage:
    kind: str  # "omitted" | "inserted"
    words: int
    text: str
    context: str


@dataclass
class IntegrityReport:
    reference_words: int
    streaming_words: int
    matched_ratio: float
    omitted_words: int
    inserted_words: int
    substitutions: int
    passages: list[Passage] = field(default_factory=list)

    def summary(self) -> str:
        om = sum(p.kind == "omitted" for p in self.passages)
        ins = sum(p.kind == "inserted" for p in self.passages)
        return (
            f"matched {self.matched_ratio:.1%} | omitted passages {om} ({self.omitted_words} words) | "
            f"inserted passages {ins} ({self.inserted_words} words) | substitutions {self.substitutions}"
        )


def compare(reference_text: str, streaming_text: str) -> IntegrityReport:
    ref, hyp = words_of(reference_text), words_of(streaming_text)
    sm = SequenceMatcher(None, ref, hyp, autojunk=False)
    passages: list[Passage] = []
    omitted = inserted = subs = 0
    for op, a, b, c, d in sm.get_opcodes():
        if op == "delete" or (op == "replace" and (b - a) - (d - c) >= MIN_PASSAGE):
            n = (b - a) - (d - c if op == "replace" else 0)
            omitted += n
            if n >= MIN_PASSAGE:
                passages.append(Passage("omitted", n, " ".join(ref[a:b]), " ".join(ref[max(0, a - 6) : b + 6])))
        elif op == "insert" or (op == "replace" and (d - c) - (b - a) >= MIN_PASSAGE):
            n = (d - c) - (b - a if op == "replace" else 0)
            inserted += n
            if n >= MIN_PASSAGE:
                passages.append(Passage("inserted", n, " ".join(hyp[c:d]), " ".join(hyp[max(0, c - 6) : d + 6])))
        elif op == "replace":
            subs += max(b - a, d - c)
    matched = sum(m.size for m in sm.get_matching_blocks())
    return IntegrityReport(len(ref), len(hyp), matched / max(1, len(ref)), omitted, inserted, subs, passages)


def batch_reference(audio: Path, model: str, language: str = "en") -> dict:
    import mlx_whisper  # noqa: PLC0415

    r = mlx_whisper.transcribe(str(audio), path_or_hf_repo=model, language=language,
                             condition_on_previous_text=False)  # fmt: skip
    return {"model": model, "language": language, "text": r["text"]}


def evaluate(audio: Path, streaming_json: Path, reference_json: Path | None, model: str, language: str = "en") -> dict:
    run = json.loads(streaming_json.read_text())
    ref_path = reference_json or audio.with_suffix(".reference.json")
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
    else:
        ref = batch_reference(audio, run.get("model", model), run.get("language", language))
        ref_path.write_text(json.dumps(ref, ensure_ascii=False, indent=1))
    rep = compare(ref["text"], " ".join(s["text"] for s in run["segments"]))
    lags = sorted(s["commit_lag_ms"] for s in run["segments"]) or [0.0]
    return {
        "summary": rep.summary(),
        "report": asdict(rep),
        "streaming": {
            "audio_s": run["audio_s"], "streaming_rtf": run["streaming_rtf"], "avg_pass_ms": run["avg_pass_ms"],
            "commit_lag_s": {"p50": lags[len(lags) // 2] / 1000, "p95": lags[int(len(lags) * 0.95)] / 1000,
                             "max": lags[-1] / 1000},
        },
        "reference": str(ref_path),
    }  # fmt: skip
