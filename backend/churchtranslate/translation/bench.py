"""Translation model benchmark on real sermon passages.

    python -m churchtranslate bench-translate --models a,b,c --out ../data/eval/translation

Writes results.json (all measurements + flags) and review.md (side-by-side
sheet for a bilingual reviewer). Speed numbers are measured; quality must be
judged by a human reviewer — automatic flags only point at likely problems.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Literal

from churchtranslate.translation.checks import check_translation, max_tokens_for
from churchtranslate.translation.llama_cpp import build_translator, has_nvidia
from churchtranslate.translation.prompt import build_messages

ALLOWED_LATIN = {"Harvard", "Keystone", "Family", "Alliance", "Erie", "County", "Center", "Walmart", "Talleyrand"}
HISTORY = 3


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


async def bench_model(model: str, passages: list[dict]) -> dict:
    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=180)
    t0 = time.perf_counter()
    await tr.start()
    start_s = time.perf_counter() - t0
    await tr.complete(build_messages("Good morning.", []), max_tokens=32)  # warm-up
    rows = []
    for p in passages:
        history: list[tuple[str, str]] = []
        for en in p["sentences"]:
            c = await tr.complete(build_messages(en, history[-HISTORY:]), max_tokens=max_tokens_for(en))
            flags = check_translation(en, c.text, ALLOWED_LATIN)
            rows.append({
                "passage": p["id"], "en": en, "ru": c.text, "total_ms": c.total_ms,
                "first_token_ms": c.first_token_ms, "generation_tps": c.generation_tps,
                "peak_memory_gb": c.peak_memory_gb, "finish_reason": c.finish_reason,
                "flags": [f.__dict__ for f in flags],
            })  # fmt: skip
            history.append((en, c.text))
    await tr.stop()
    totals = [r["total_ms"] for r in rows]
    words = sum(len(r["en"].split()) for r in rows)
    flag_counts: dict[str, int] = {}
    for r in rows:
        for f in r["flags"]:
            flag_counts[f["code"]] = flag_counts.get(f["code"], 0) + 1
    return {
        "model": model,
        "startup_s": round(start_s, 1),
        "segments": len(rows),
        "latency_ms": {"median": round(statistics.median(totals)), "p95": round(_pct(totals, 0.95)),
                       "max": round(max(totals))},
        "ms_per_english_word": round(sum(totals) / words, 1),
        "first_token_ms_median": round(statistics.median(r["first_token_ms"] or 0 for r in rows)),
        "generation_tps_median": round(statistics.median(r["generation_tps"] or 0 for r in rows), 1),
        "peak_memory_gb": max(r["peak_memory_gb"] or 0 for r in rows),
        "flag_counts": flag_counts,
        "rows": rows,
    }  # fmt: skip


def write_review(results: list[dict], out: Path) -> None:
    names = [r["model"].split("/")[-1] for r in results]
    lines = ["# Translation review sheet", "",
             "Real sermon passages (used with permission). For each sentence, mark the best Russian "
             "translation and note any **omission, addition, meaning change, wrong term or unnatural Russian**. "
             "⚠ = automatic check flag (a hint, not a verdict).", "",
             "| Model | Median latency | p95 | ms / English word | Peak memory | Flags |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for r in results:
        lines.append(f"| {r['model'].split('/')[-1]} | {r['latency_ms']['median']} ms | {r['latency_ms']['p95']} ms | "
                     f"{r['ms_per_english_word']} | {r['peak_memory_gb']} GB | "
                     f"{sum(r['flag_counts'].values())} {r['flag_counts'] or ''} |")  # fmt: skip
    n = len(results[0]["rows"])
    current = None
    for i in range(n):
        en = results[0]["rows"][i]["en"]
        if results[0]["rows"][i]["passage"] != current:
            current = results[0]["rows"][i]["passage"]
            lines += ["", f"## {current}", ""]
        lines.append(f"**{i + 1}. EN:** {en}  ")
        for name, r in zip(names, results, strict=True):
            row = r["rows"][i]
            warn = " ⚠ " + "; ".join(f["message"] for f in row["flags"]) if row["flags"] else ""
            lines.append(f"- *{name}*: {row['ru']}{warn}  ")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


async def run(models: list[str], fixture: Path, out_dir: Path) -> list[dict]:
    passages = json.loads(fixture.read_text())["passages"]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for m in models:
        r = await bench_model(m, passages)
        results.append(r)
        (out_dir / f"{m.split('/')[-1]}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"{m}: median {r['latency_ms']['median']} ms, p95 {r['latency_ms']['p95']} ms, "
              f"{r['ms_per_english_word']} ms/word, peak {r['peak_memory_gb']} GB, flags {r['flag_counts']}",
              flush=True)  # fmt: skip
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    write_review(results, out_dir / "review.md")
    return results


async def bench_pipeline(model: str, passages: list[dict], mode: Literal["fast", "balanced", "maximum"]) -> dict:
    """Run the real TranslationService (translation + verification) over the passages, one sentence per thought."""
    from churchtranslate.contracts import FinalTranscriptSegment  # noqa: PLC0415
    from churchtranslate.settings.schema import TranslationSettings  # noqa: PLC0415
    from churchtranslate.translation.service import ThoughtGrouper, TranslationService  # noqa: PLC0415

    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=180)
    await tr.start()
    rows: list[dict] = []
    for p in passages:
        out = []

        async def emit(t, out=out):
            if t.status != "pending":
                out.append(t)

        cfg = TranslationSettings(verification_mode=mode, min_words=1, max_sentences=1, context_segments=HISTORY)
        svc = TranslationService(tr, cfg, emit)
        svc.start()
        g = ThoughtGrouper("bench", cfg)
        for i, en in enumerate(p["sentences"]):
            seg = FinalTranscriptSegment(session_id="bench", sequence=i, start_s=i, end_s=i + 0.5, verbatim_text=en,
                                         readable_text=en, words=[], asr_provider="-", asr_model="-")  # fmt: skip
            for t in g.add(seg):
                await svc.submit(t)
        await svc.drain()
        rows += [{"passage": p["id"], "en": t.en_text, "ru": t.ru_text, "needs_attention": t.needs_attention,
                  "verification": t.verification, "flags": [f.model_dump() for f in t.flags],
                  "latency_ms": t.latency_ms} for t in out]  # fmt: skip
    await tr.stop()
    total = [r["latency_ms"].get("queue_and_translate", 0) for r in rows]
    return {
        "model": model, "mode": mode, "segments": len(rows),
        "reviewed": sum(r["verification"].get("reviewed", False) for r in rows),
        "retried": sum(r["verification"].get("retried", False) for r in rows),
        "fixed_by_retry": sum(r["verification"].get("kept") == "retry" for r in rows),
        "needs_attention": sum(r["needs_attention"] for r in rows),
        "latency_ms": {"median": round(statistics.median(total)), "p95": round(_pct(total, 0.95)),
                       "max": round(max(total))},
        "rows": rows,
    }  # fmt: skip
