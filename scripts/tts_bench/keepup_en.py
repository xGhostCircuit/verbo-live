"""RE6: does the English voice keep up? Real Kokoro/Piper voices (app engine path) read every English thought of a
5-min Russian clip (RE5 results, live-pace translation). Simulates the speaking timeline: a thought can start once
it is translated (start_s + processing) and the previous one has finished."""
import json, sys, time
from churchtranslate.tts.voices_en import BY_ID_EN, build_engine_en, normalize_en

clip = sys.argv[1]
rows = json.load(open(clip))["thoughts"]
out = {}
for vid in sys.argv[2:]:
    eng = build_engine_en(BY_ID_EN[vid]); eng.load()
    free, lags, synth, spoken = 0.0, [], [], 0.0
    for r in rows:
        text = (r.get("ru_text") or "").strip()
        if not text:
            continue
        t = time.perf_counter(); a, sr = eng.synthesize(normalize_en(text)); el = time.perf_counter() - t
        dur = len(a) / sr; synth.append(el); spoken += dur
        ready = r["start_s"] + (r["latency_ms"].get("processing") or 0) / 1000 + el  # thought end ~ start + speech
        start = max(ready, free); free = start + dur
        lags.append(start - r["start_s"])
    last_end = max(r["start_s"] for r in rows)
    out[vid] = {"thoughts": len(lags), "english_speech_s": round(spoken, 1), "clip_s": round(last_end, 1),
                "synth_p50_s": round(sorted(synth)[len(synth)//2], 3), "synth_max_s": round(max(synth), 3),
                "lag_p50_s": round(sorted(lags)[len(lags)//2], 1), "lag_max_s": round(max(lags), 1),
                "lag_end_s": round(lags[-1], 1)}
    print(vid, out[vid], flush=True)
    getattr(eng, "close", lambda: None)()
