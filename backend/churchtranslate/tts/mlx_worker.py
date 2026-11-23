"""Isolated Russian voice worker (Apple Silicon, mlx-audio). Own process, like the translator,
so a GPU voice model cannot destabilize speech recognition.

Protocol: JSON lines.
  <- {"ready": true, "load_ms": x, "sample_rate": n}                     (once)
  -> {"text": "...", "rate": 1.0, "options": {...}}
  <- {"audio_b64": "<int16 little-endian mono>", "sample_rate": n, "ms": x} | {"error": "..."}
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import sys
import time
from typing import Any


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--options", default="{}")
    # Kokoro (English, RE6) has no model type in its config and a local folder has no repo name to infer it from
    ap.add_argument("--model-type", default="")
    args = ap.parse_args()
    base = json.loads(args.options)
    out = sys.stdout
    sys.stdout = sys.stderr  # libraries print progress; only protocol lines go to the real stdout

    import numpy as np  # noqa: PLC0415
    from mlx_audio.tts.utils import load  # noqa: PLC0415

    t0 = time.perf_counter()
    model: Any = load(args.model, **({"model_type": args.model_type} if args.model_type else {}))
    accepts = set(inspect.signature(model.generate).parameters)
    sr = int(getattr(model, "sample_rate", 24000))
    out.write(
        json.dumps({"ready": True, "load_ms": round((time.perf_counter() - t0) * 1000), "sample_rate": sr}) + "\n"
    )
    out.flush()
    for line in sys.stdin:
        try:
            req = json.loads(line)
            kw = {**base, **req.get("options", {})}
            if "speed" in accepts and req.get("rate", 1.0) != 1.0:
                kw["speed"] = req["rate"]
            t = time.perf_counter()
            parts = list(model.generate(text=req["text"], **kw))
            audio = np.concatenate([np.asarray(p.audio, dtype=np.float32).reshape(-1) for p in parts])
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            msg = {"audio_b64": base64.b64encode(pcm).decode(), "sample_rate": parts[0].sample_rate,
                   "ms": round((time.perf_counter() - t) * 1000)}  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - reported to the caller; the worker keeps running
            msg = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        out.write(json.dumps(msg) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
