"""Whisper round-trip: does each voice say the right words? Run in the backend env.

Character error rate (CER) of Whisper large-v3-turbo transcripts vs the text the voice was asked to say.
Low CER = intelligible, nothing skipped or invented. It does NOT measure naturalness or stress; that
needs a human listener.
"""

import json
import re
import sys
from pathlib import Path

import mlx_whisper

from churchtranslate.tts.normalize import normalize_for_speech

BENCH = Path(__file__).parent
SENT = {s["id"]: s for s in json.loads((BENCH / "sentences.json").read_text())}
MODEL = "mlx-community/whisper-large-v3-turbo"  # or a local snapshot folder


def clean(t: str) -> str:
    t = normalize_for_speech(t).lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def cer(ref: str, hyp: str) -> float:
    a, b = clean(ref), clean(hyp)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(a))


voices = sys.argv[1:] or sorted(p.name for p in (BENCH / "out").iterdir() if p.is_dir())
for v in voices:
    d = BENCH / "out" / v
    tj = json.loads((d / "timing.json").read_text())
    if "error" in tj or tj.get("cer_median") is not None:
        continue
    for row in tj["rows"]:
        wav = d / f"{row['id']:02d}.wav"
        if not wav.exists():
            continue
        hyp = mlx_whisper.transcribe(str(wav), path_or_hf_repo=MODEL, language="ru", temperature=0.0,
                                     condition_on_previous_text=False)["text"].strip()
        row["heard"], row["cer"] = hyp, round(cer(SENT[row["id"]]["spoken"], hyp), 3)
    cers = sorted(r["cer"] for r in tj["rows"] if "cer" in r)
    tj["cer_median"] = cers[len(cers) // 2] if cers else None
    tj["cer_mean"] = round(sum(cers) / len(cers), 3) if cers else None
    tj["bad_sentences"] = sum(1 for c in cers if c > 0.15)
    (d / "timing.json").write_text(json.dumps(tj, ensure_ascii=False, indent=1))
    print(v, "CER mean", tj["cer_mean"], "bad", tj["bad_sentences"])
