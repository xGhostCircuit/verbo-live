"""Shared helpers for the TTS voice benchmark (dev only)."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BENCH = Path(__file__).parent
SENTENCES = json.loads((BENCH / "sentences.json").read_text())


def run(voice_id: str, load, synth, meta: dict) -> None:
    """load() -> state; synth(state, text) -> (np.ndarray float32 mono, sample_rate)."""
    out = BENCH / "out" / voice_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        state = load()
    except Exception as e:  # noqa: BLE001
        (out / "timing.json").write_text(json.dumps({"voice": voice_id, **meta, "error": f"load: {e!r}"[:500]}))
        print(voice_id, "LOAD FAIL", e)
        return
    load_s = time.perf_counter() - t0
    synth(state, "Здравствуйте.")  # warm-up
    rows = []
    for item in SENTENCES:
        t = time.perf_counter()
        try:
            audio, sr = synth(state, item["spoken"])
        except Exception as e:  # noqa: BLE001
            rows.append({"id": item["id"], "error": repr(e)[:300]})
            print(voice_id, item["id"], "FAIL", e)
            continue
        dt = time.perf_counter() - t
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        sf.write(out / f"{item['id']:02d}.wav", audio, sr)
        dur = len(audio) / sr
        rows.append({"id": item["id"], "synth_s": round(dt, 3), "audio_s": round(dur, 3),
                     "rtf": round(dt / dur, 3) if dur else None})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if sys.platform == "darwin" else 1024**2)
    ok = [r for r in rows if "rtf" in r and r["rtf"]]
    summary = {
        "voice": voice_id, **meta, "load_s": round(load_s, 2), "peak_rss_gb": round(peak, 2),
        "rtf_median": round(float(np.median([r["rtf"] for r in ok])), 3) if ok else None,
        "short_sentence_s": next((r["synth_s"] for r in rows if r["id"] == 1 and "synth_s" in r), None),
        "failed": sum(1 for r in rows if "error" in r), "rows": rows,
    }
    (out / "timing.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(voice_id, "rtf", summary["rtf_median"], "load", summary["load_s"], "failed", summary["failed"])
