"""Expressive speech benchmark (step 13, E12 objective part + blind listening page).

    python -m churchtranslate bench-expressive TRACE STEP12_RESULTS SERMON_WAV --out DIR [--n 30]

1. Analyzes every English sentence of the recorded trace from the REAL sermon audio (same as live).
2. Plans every translated unit of the step-12 adaptive run (its real Qwen3.6 Russian) → how often each feature fires.
3. Speaks a sample in 4 conditions with real voices: Silero Ксения natural / expressive, Qwen3-TTS Ryan natural /
   studio (style instruction). Measures length, synthesis time, intelligibility (Whisper round trip CER, as step 9)
   and whether a planned stress is audible (pitch of the stressed Russian word vs the rest of the sentence, word
   located by Whisper word timestamps; compared with the same word in the natural rendering).
4. Writes a blind A/B listening page (listening/index.html). Naturalness is NOT measured by any of this: it needs a
   Russian-speaking listener (E12). No YouTube-equivalence claim.
"""

from __future__ import annotations

import itertools
import json
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

STUDIO_VOICE = "qwen-ryan"  # Qwen3-TTS 1.7B CustomVoice (accepts a style instruction); CER 2.3 % in step 9
WHISPER = "mlx-community/whisper-large-v3-turbo"


def _clean(t: str) -> str:
    from churchtranslate.tts.normalize import normalize_for_speech  # noqa: PLC0415

    t = normalize_for_speech(t).lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


# Whisper's known hallucination on the silence at the end of a clip ("To be continued..."): not said by the voice.
_TAIL = re.compile(r"\s*(Продолжение следует|Субтитры (сделал|создавал)|Спасибо за просмотр).*$", re.S)


def cer(ref: str, hyp: str) -> float:
    a, b = _clean(ref), _clean(_TAIL.sub("", hyp))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(a))


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(p * (len(xs) - 1)))], 3)


def stress_lift(audio: np.ndarray, sr: int, words: list[dict[str, Any]], targets: list[str]) -> float | None:
    """Pitch (semitones, p90) of the target words minus the median pitch of the rest of the sentence."""
    import librosa  # noqa: PLC0415

    y = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    st = 12 * np.log2(np.where(voiced, f0, np.nan) / 100.0)
    times = np.arange(len(st)) * 0.01
    want = {_clean(w) for t in targets for w in t.split()}
    inside = np.zeros(len(st), dtype=bool)
    hit = False
    for w in words:
        if _clean(w["word"]) in want:
            inside |= (times >= w["start"]) & (times <= w["end"])
            hit = True
    a, b = st[inside & ~np.isnan(st)], st[~inside & ~np.isnan(st)]
    if not hit or len(a) < 3 or len(b) < 10:
        return None
    return float(np.percentile(a, 90) - np.median(b))


async def run(trace_path: Path, step12: Path, wav: Path, out: Path, n: int = 30) -> dict[str, Any]:
    import mlx_whisper  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from churchtranslate.listener.hub import encode_mp3  # noqa: PLC0415
    from churchtranslate.prosody.analyze import Baseline, analyze  # noqa: PLC0415
    from churchtranslate.prosody.planner import plan_speech  # noqa: PLC0415
    from churchtranslate.translation.prompt import active_glossary  # noqa: PLC0415
    from churchtranslate.tts.expressive import render  # noqa: PLC0415
    from churchtranslate.tts.normalize import normalize_for_speech  # noqa: PLC0415
    from churchtranslate.tts.voices import BY_ID, build_engine  # noqa: PLC0415

    trace = json.loads(trace_path.read_text())
    rows = json.loads(step12.read_text())["policies"]["adaptive"]["rows"]
    audio, sr = sf.read(str(wav), dtype="float32")
    off = trace["start_s"]
    base, feats, segs, an_ms = Baseline(), {}, {}, []
    for s in trace["segments"]:
        g = s["segment"]
        segs[g["segment_id"]] = g
        a, b = int((off + g["start_s"] - 0.05) * sr), int((off + g["end_s"] + 0.05) * sr)
        words = [(w["text"], w["start_s"], w["end_s"]) for w in g["words"]]
        if not words:
            continue
        f = base.apply(analyze(audio[a:b], g["start_s"] - 0.05, words, g["segment_id"]))
        feats[g["segment_id"]] = f
        an_ms.append(f.ms)
    gl = active_glossary()

    def plans(r: dict[str, Any], profile: str) -> Any:
        ids = r["segment_ids"]
        fs = [feats.get(i) for i in ids]
        gaps = [segs[b]["start_s"] - segs[a]["end_s"] for a, b in itertools.pairwise(ids)]
        behind = r["play_start"] - r["translated_at"] > 1.0  # the voice was still speaking earlier sentences
        return plan_speech(profile, normalize_for_speech(r["ru"]), fs, gaps, behind, gl)  # type: ignore[arg-type]

    every = [(r, plans(r, "expressive")) for r in rows if r["ru"]]
    stressed = [x for x in every if x[1].stress]
    cover = {"units": len(every), "with_stress": len(stressed),
             "stress_words": sum(len(p.stress) for _, p in every),
             "stress_dropped_no_sure_russian": sum(sum("not carried" in s for s in p.reasons) for _, p in every),
             "rate_changed": sum(abs(p.rate - 1) > 0.004 for _, p in every),
             "rate_range": [round(min(p.rate for _, p in every), 3), round(max(p.rate for _, p in every), 3)],
             "pauses_added": sum(sum(b > 0 for b in p.breaks_s) for _, p in every),
             "gain_db_range": [round(min(p.gain_db for _, p in every), 1), round(max(p.gain_db for _, p in every), 1)],
             "analysis_ms_p50": _pct(an_ms, 0.5), "analysis_ms_p95": _pct(an_ms, 0.95),
             "stress_examples": [{"en": r["en"], "ru": [s.ru for s in p.stress], "from": [s.en for s in p.stress]}
                                 for r, p in stressed[:12]]}  # fmt: skip
    rest = [x for x in every if not x[1].stress]
    k = min(len(stressed), n // 2)
    step = max(1, len(rest) // max(1, n - k))
    sample = sorted(stressed[:: max(1, len(stressed) // max(1, k))][:k] + rest[::step][: n - k],
                    key=lambda x: x[0]["seq"])  # fmt: skip
    print(json.dumps(cover, ensure_ascii=False), flush=True)

    conds = [("silero-natural", "silero-xenia", "natural"), ("silero-expressive", "silero-xenia", "expressive"),
             ("qwen-natural", STUDIO_VOICE, "natural"), ("qwen-studio", STUDIO_VOICE, "studio")]  # fmt: skip
    listen = out / "listening"
    listen.mkdir(parents=True, exist_ok=True)
    engines: dict[str, Any] = {}
    items: list[dict[str, Any]] = [{"seq": r["seq"], "en": r["en"], "ru": r["ru"], "plan": p.summary()}
                                   for r, p in sample]  # fmt: skip
    for name, voice, profile in conds:
        if voice not in engines:
            engines[voice] = build_engine(BY_ID[voice])
            engines[voice].load()
        eng = engines[voice]
        for it, (r, _p) in zip(items, sample, strict=True):
            plan = plans(r, profile)
            t0 = time.perf_counter()
            if profile == "natural":
                a, rate_sr = eng.synthesize(plan.text, 1.0)
            else:
                a, rate_sr = render(eng, plan, plan.rate)
            synth = time.perf_counter() - t0
            a = np.asarray(a, dtype=np.float32)
            mp3 = listen / name / f"{r['seq']:03d}.mp3"
            mp3.parent.mkdir(exist_ok=True)
            mp3.write_bytes(encode_mp3(a, rate_sr))
            heard: dict[str, Any] = mlx_whisper.transcribe(  # pyright: ignore[reportAssignmentType]
                str(mp3), path_or_hf_repo=WHISPER, language="ru", temperature=0.0,
                condition_on_previous_text=False, word_timestamps=True,
            )  # fmt: skip
            words = [w for s in heard["segments"] for w in s.get("words", [])]
            targets = it["plan"]["stress"]
            it[name] = {"duration_s": round(len(a) / rate_sr, 2), "synth_s": round(synth, 2), "heard": heard["text"],
                        "cer": round(cer(plan.text, heard["text"]), 3), "plan": plan.summary(),
                        "stress_lift_st": (round(v, 2) if (v := stress_lift(a, rate_sr, words, targets)) is not None
                                           else None) if targets else None}  # fmt: skip
        print(name, "done", flush=True)
    for e in engines.values():
        if hasattr(e, "close"):
            e.close()

    summary: dict[str, Any] = {}
    for name, _v, _p in conds:
        c = [it[name]["cer"] for it in items]
        d = [it[name]["duration_s"] for it in items]
        s = [it[name]["synth_s"] for it in items]
        lift = [it[name]["stress_lift_st"] for it in items if it[name]["stress_lift_st"] is not None]
        summary[name] = {"cer_mean": round(statistics.mean(c), 3), "bad_over_15pct": sum(x > 0.15 for x in c),
                         "total_audio_s": round(sum(d), 1), "synth_s_p50": _pct(s, 0.5), "synth_s_p95": _pct(s, 0.95),
                         "rtf": round(sum(s) / max(sum(d), 1e-6), 3),
                         "stress_lift_st_median": round(statistics.median(lift), 2) if lift else None,
                         "stress_measured": len(lift)}  # fmt: skip
    res = {"trace": trace_path.name, "sample": len(items), "coverage": cover, "summary": summary, "items": items}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (listen / "index.html").write_text(listening_page(items))
    return res


def listening_page(items: list[dict[str, Any]]) -> str:
    """Blind A/B: for each sentence, natural vs expressive (Silero) and natural vs studio (Qwen), order shuffled."""
    rng = random.Random(13)
    pairs = []
    for it in items:
        for test, a, b in (("silero", "silero-natural", "silero-expressive"), ("qwen", "qwen-natural", "qwen-studio")):
            flip = rng.random() < 0.5
            x, y = (b, a) if flip else (a, b)
            pairs.append({"id": f"{it['seq']}-{test}", "test": test, "en": it["en"], "ru": it["ru"],
                          "A": f"{x}/{it['seq']:03d}.mp3", "B": f"{y}/{it['seq']:03d}.mp3",
                          "key": {"A": x, "B": y}})  # fmt: skip
    rng.shuffle(pairs)
    data = json.dumps(pairs, ensure_ascii=False)
    return LISTEN_HTML.replace("__DATA__", data)


LISTEN_HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Listening test</title>
<style>
:root{--bg:#f7f6f3;--fg:#1d1d1f;--muted:#666;--card:#fff;--line:#ddd;--acc:#2a6df4}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--muted:#999;--card:#222;--line:#333;--acc:#6aa0ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin:12px 0}
.en{color:var(--muted);font-size:14px}.ru{margin:6px 0 10px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
audio{width:100%;max-width:320px;height:36px}
label{margin-right:12px;white-space:nowrap}
button{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:15px}
small{color:var(--muted)}
</style></head><body><main>
<h1>Listening test: plain vs expressive voice</h1>
<p>Each card has the same Russian sentence spoken two ways, <b>A</b> and <b>B</b>, in random order. Pick the one that
sounds more natural for a sermon interpreter. Tick “something sounds wrong” if a word is stressed oddly, it sounds
theatrical, or a word is wrong. When done, press <b>Download answers</b> and save the file in this folder.</p>
<p><small>Progress: <span id="n">0</span> / <span id="t"></span></small></p>
<div id="cards"></div>
<p><button id="dl">Download answers</button></p>
</main><script>
const P = __DATA__;
const ans = {};
const cards = document.getElementById("cards");
document.getElementById("t").textContent = P.length;
P.forEach((p, i) => {
  const c = document.createElement("div"); c.className = "card";
  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  c.innerHTML = `<div class="en">${i + 1}. ${esc(p.en)}</div><div class="ru">${esc(p.ru)}</div>
  <div class="row"><b>A</b><audio controls preload="none" src="${p.A}"></audio></div>
  <div class="row"><b>B</b><audio controls preload="none" src="${p.B}"></audio></div>
  <div class="row" style="margin-top:8px">
  <label><input type="radio" name="${p.id}" value="A"> A better</label>
  <label><input type="radio" name="${p.id}" value="same"> Same</label>
  <label><input type="radio" name="${p.id}" value="B"> B better</label>
  <label><input type="checkbox" data-wrong="${p.id}"> something sounds wrong</label></div>`;
  cards.appendChild(c);
});
cards.addEventListener("change", (e) => {
  const t = e.target, id = t.name || t.dataset.wrong;
  const p = P.find((x) => x.id === id); if (!p) return;
  ans[id] = ans[id] || {id, test: p.test, key: p.key};
  if (t.type === "radio") ans[id].choice = t.value; else ans[id].wrong = t.checked;
  document.getElementById("n").textContent = Object.values(ans).filter((a) => a.choice).length;
});
document.getElementById("dl").onclick = () => {
  const blob = new Blob([JSON.stringify(Object.values(ans), null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "answers.json"; a.click();
};
</script></body></html>
"""
