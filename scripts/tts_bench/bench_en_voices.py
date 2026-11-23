"""RE6: English voice candidates read 12 real Russian→English sermon translations (RU→EN eval RE4/RE5).

Measures speed (rtf = synthesis time / audio length) and a Whisper round-trip word error rate (do they say the right
words). Naturalness is for the owner's ears. Run in the backend env:  uv run --no-sync python bench_en_voices.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(__file__).parent / "out_en"  # audio stays out of git
SENTENCES = [
    "And Christ corrected what Adam did, and then accomplished what Adam was unable to do.",
    "Although He was a Son, yet through suffering He learned obedience.",
    "God comes to us only by grace, and we come to God only by faith and only through Christ.",
    "This is chapter 9, verse 6, friends, \"For unto us a child is born, unto us a son is given.\"",
    "Through his knowledge, my righteous servant will justify many, and he will bear their sins.",
    "Well, perhaps you might rightly ask me, why Adam, the Exodus, and Christ?",
    "And perhaps most obviously, it is the Lord's Supper, when Christ Himself said, \"Do this in remembrance of Me.\"",
    "When we read these chapters, our beloved 53rd chapter of Isaiah, Christ is not just a king, he is a warrior-king.",
    "Then came the temptation, Eve was deceived by the cunning of Satan, she fell, and then she drew Adam into her "
    "fall, and with him the entire human race.",
    "There is something greater, friends. The Apostle Paul, in the letter to the Hebrews, compares Christ and Moses.",
    "You will no longer call me Baal, and I will remove the names of the Baals from her mouth.",
    "So, those who lived before Christ were only waiting for the day when sin would be completely and perfectly "
    "redeemed by the substitutionary death of the suffering Savior.",
]

M = "/Volumes/Projects/Mac/Verbo Live Translator/models"
KOKORO = "mlx-community/Kokoro-82M-bf16"
QWEN = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
CANDIDATES: list[tuple[str, str, str, dict]] = [
    *[(f"kokoro-{v}", g, "kokoro", {"voice": v, "lang_code": v[0]}) for v, g in [
        ("af_heart", "female"), ("af_bella", "female"), ("bf_emma", "female"),
        ("am_michael", "male"), ("am_fenrir", "male"), ("am_puck", "male"), ("bm_george", "male")]],
    *[(f"piper-{n}", g, "piper", {"file": f}) for n, g, f in [
        ("lessac", "female", "en_US-lessac-high"), ("amy", "female", "en_US-amy-medium"),
        ("alba", "female", "en_GB-alba-medium"), ("ryan", "male", "en_US-ryan-high"),
        ("joe", "male", "en_US-joe-medium"), ("northern_english_male", "male", "en_GB-northern_english_male-medium")]],
    *[(f"qwen-{v}", g, "qwen", {"voice": v, "lang_code": "english"}) for v, g in [
        ("ryan", "male"), ("aiden", "male"), ("serena", "female"), ("vivian", "female")]],
    *[(f"macos-{v.lower()}", g, "macos", {"voice": v}) for v, g in [
        ("Samantha", "female"), ("Karen", "female"), ("Moira", "female"), ("Daniel", "male")]],
]  # fmt: skip


def mlx_voices(repo: str, kind: str) -> None:
    from mlx_audio.tts.utils import load_model

    model = load_model(repo)
    for vid, _g, k, opt in CANDIDATES:
        if k != kind:
            continue
        rows = []
        for i, s in enumerate(SENTENCES):
            t = time.perf_counter()
            a = np.concatenate([np.asarray(p.audio, dtype=np.float32).reshape(-1) for p in model.generate(text=s, **opt)])
            rows.append(save(vid, i, a, 24000, time.perf_counter() - t))
        done(vid, rows)


def piper_voices() -> None:
    from piper import PiperVoice

    for vid, _g, k, opt in CANDIDATES:
        if k != "piper":
            continue
        v = PiperVoice.load(f"{M}/piper/{opt['file']}.onnx", espeak_data_dir=f"{M}/piper/espeak-ng-data")
        rows = []
        for i, s in enumerate(SENTENCES):
            t = time.perf_counter()
            ch = list(v.synthesize(s))
            a = np.concatenate([c.audio_float_array for c in ch])
            rows.append(save(vid, i, a, ch[0].sample_rate, time.perf_counter() - t))
        done(vid, rows)


def macos_voices() -> None:
    for vid, _g, k, opt in CANDIDATES:
        if k != "macos":
            continue
        rows = []
        for i, s in enumerate(SENTENCES):
            f = OUT / vid / f"{i:02d}.aiff"
            f.parent.mkdir(parents=True, exist_ok=True)
            t = time.perf_counter()
            subprocess.run(["say", "-v", opt["voice"], "-o", str(f), s], check=True)
            a, sr = sf.read(f, dtype="float32")
            f.unlink()
            rows.append(save(vid, i, a, sr, time.perf_counter() - t))
        done(vid, rows)


def save(vid: str, i: int, a: np.ndarray, sr: int, el: float) -> dict:
    d = OUT / vid
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{i:02d}.wav", a, sr)
    return {"id": i, "audio_s": round(len(a) / sr, 2), "synth_s": round(el, 3)}


def done(vid: str, rows: list[dict]) -> None:
    rows_rtf = [r["synth_s"] / r["audio_s"] for r in rows[1:]]  # first sentence includes warm-up
    (OUT / vid / "timing.json").write_text(json.dumps({"rows": rows, "rtf": round(float(np.median(rows_rtf)), 3)}))
    print(vid, "rtf", round(float(np.median(rows_rtf)), 3), flush=True)


def words(t: str) -> list[str]:
    t = t.lower().replace("’", "'").replace("53rd", "fifty third").replace("9", "nine").replace("6", "six")
    return re.sub(r"[^a-z' ]", " ", t.replace("-", " ")).split()


def wer(ref: str, hyp: str) -> float:
    a, b = words(ref), words(hyp)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(a))


def whisper_check() -> None:
    import mlx_whisper

    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        tj = json.loads((d / "timing.json").read_text())
        for r in tj["rows"]:
            heard = mlx_whisper.transcribe(str(d / f"{r['id']:02d}.wav"), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                           language="en", temperature=0.0, condition_on_previous_text=False)["text"].strip()  # fmt: skip
            r["heard"], r["wer"] = heard, round(wer(SENTENCES[r["id"]], heard), 3)
        ws = [r["wer"] for r in tj["rows"]]
        tj["wer_mean"], tj["bad_of_12"] = round(sum(ws) / len(ws), 3), sum(w > 0.1 for w in ws)
        (d / "timing.json").write_text(json.dumps(tj, indent=1))
        print(d.name, "WER", tj["wer_mean"], "bad", tj["bad_of_12"], flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("all", "synth"):
        piper_voices()
        macos_voices()
        mlx_voices(KOKORO, "kokoro")
        mlx_voices(QWEN, "qwen")
    if step in ("all", "check"):
        whisper_check()
    (OUT.parent / "candidates.json").write_text(json.dumps(
        {"sentences": SENTENCES, "voices": [{"id": v, "gender": g, "engine": k} for v, g, k, _ in CANDIDATES]}, indent=1))
