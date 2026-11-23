"""Russian → English translation benchmark on a real Russian sermon (step RE2).

    python -m churchtranslate bench-ru-en <streaming.json from `transcribe --language ru`> --out <dir>

Feeds the live recognizer's finalized Russian sentences, in order, through the same grouping and translation
service the app uses (real local model), as fast as the model allows. Writes results.json (every thought, timings,
flags) and review.md (Russian | English side by side for a bilingual reviewer). Speed is measured; quality must be
judged by a person — the automatic flags only point at likely problems.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

from churchtranslate.bible.english import EnglishBible
from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation, TranslationStatus
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.llama_cpp import build_translator, has_nvidia
from churchtranslate.translation.ru_en import RuEnTranslationService, RuThoughtGrouper


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))] if xs else 0.0


async def run(streaming: Path, out: Path, model: str, speed: float = 1.0, english_bible: str = "esv") -> dict:
    """speed: sentences arrive at the sermon's real pace (1.0 = live; each finalized when the recognizer committed
    it). 0 = all at once (overloads the queue, so the meaning review is skipped as "busy" — not a live condition)."""
    segs = json.loads(streaming.read_text())["segments"]
    cfg = TranslationSettings()
    done: list[ThoughtTranslation] = []

    async def emit(t: ThoughtTranslation) -> None:
        if t.status != TranslationStatus.PENDING:
            done.append(t)

    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=180)
    t0 = time.perf_counter()
    await tr.start()
    startup_s = time.perf_counter() - t0
    bible = EnglishBible(english_bible)
    svc = RuEnTranslationService(tr, cfg, emit, bible)
    svc.start()
    g = RuThoughtGrouper("bench", cfg)
    t_start = time.perf_counter()
    for i, s in enumerate(segs):
        if speed > 0:  # wait until this sentence would be final in a live session; release paused thoughts
            due = (s["end"] + s.get("commit_lag_ms", 0) / 1000) / speed
            while (now := time.perf_counter() - t_start) < due:
                for t in g.tick(now * speed):
                    await svc.submit(t)
                await asyncio.sleep(min(0.1, due - now))
        seg = FinalTranscriptSegment(session_id="bench", sequence=i, start_s=s["start"], end_s=s["end"],
                                     verbatim_text=s["text"], readable_text=s["text"], words=[],
                                     asr_provider="mlx_whisper", asr_model="recorded")  # fmt: skip
        for t in g.add(seg):
            await svc.submit(t)
    for t in g.flush():
        await svc.submit(t)
    await svc.drain(timeout_s=1800)
    await tr.stop()

    lat = [t.latency_ms.get("translate", 0) / 1000 for t in done if t.status == TranslationStatus.TRANSLATED]
    total = [t.latency_ms.get("processing", 0) / 1000 for t in done]  # translate + checks + review + retry
    ru_words = sum(len(t.en_text.split()) for t in done)
    flags: dict[str, int] = {}
    for t in done:
        for f in t.flags:
            flags[f.code] = flags.get(f.code, 0) + 1
    summary = {
        "model": model, "startup_s": round(startup_s, 1), "segments": len(segs), "thoughts": len(done),
        "translated": sum(t.status == TranslationStatus.TRANSLATED for t in done),
        "failed": sum(t.status == TranslationStatus.FAILED for t in done),
        "covered_segments": len({i for t in done for i in t.source_segment_ids}),
        "russian_words": ru_words, "english_words": sum(len((t.ru_text or "").split()) for t in done),
        "translate_s": {"p50": round(_pct(lat, 0.5), 2), "p95": round(_pct(lat, 0.95), 2),
                        "max": round(max(lat, default=0), 2), "mean": round(statistics.fmean(lat), 2) if lat else 0},
        "with_checking_s": {"p50": round(_pct(total, 0.5), 2), "p95": round(_pct(total, 0.95), 2),
                            "max": round(max(total, default=0), 2)},
        "speed": speed, "verification_mode": cfg.verification_mode, "reviewed": svc.reviewed, "retried": svc.retried,
        "fixed_by_retry": svc.fixed, "review_skipped_busy": svc.review_skipped,
        "flags": flags, "needs_attention": sum(t.needs_attention for t in done),
        "english_bible": bible.active, "bible_references": [f"{x.syn_ref} = {x.en_ref}" for t in done
                                                             for x in t.scripture],
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    rows = [t.model_dump(mode="json", include={"sequence", "start_s", "en_text", "ru_text", "status", "flags",
                                               "latency_ms", "release", "error", "verification",
                                               "needs_attention", "scripture"}) for t in done]  # fmt: skip
    (out / "results.json").write_text(json.dumps({"summary": summary, "thoughts": rows}, ensure_ascii=False, indent=1))
    lines = [f"# Russian → English review — {streaming.name}", "", f"Model: `{model}`. Machine translation by a local "
             "AI model; automatic flags in brackets. Please mark anything wrong, missing or added.", "",
             "| # | Time | Russian (recognized) | English (translated) |", "|---|---|---|---|"]  # fmt: skip
    for t in done:
        f = " ".join(f"[{x.code}]" for x in t.flags)
        f += "".join(f" [Bible: «{x.syn_ref}» = {x.en_ref}, {x.english_edition.upper()}]" for x in t.scripture)
        en = t.ru_text if t.status == TranslationStatus.TRANSLATED else f"**FAILED** ({t.error})"
        lines.append(f"| {t.sequence} | {int(t.start_s // 60)}:{int(t.start_s % 60):02d} | {t.en_text} | {en} {f} |")
    (out / "review.md").write_text("\n".join(lines) + "\n")
    return summary


async def verify_eval(model: str, fixture: Path, out: Path | None = None) -> dict:
    """Measure the Russian → English checks and reviewer on the labeled set (verification_cases_ru_en.json)."""
    from churchtranslate.translation.checks import worst  # noqa: PLC0415
    from churchtranslate.translation.ru_en_verify import RuEnVerifier, check_ru_en  # noqa: PLC0415

    cases = json.loads(fixture.read_text())["cases"]
    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=120)
    await tr.start()
    v = RuEnVerifier(tr)
    rows = []
    for c in cases:
        flags = check_ru_en(c["ru"], c["en"])
        r = await v.verify(c["ru"], c["en"], c.get("context_ru", ""))
        rows.append({**c, "det": worst(flags) in ("high", "medium"), "det_flags": [f.code for f in flags],
                     "sem": r.verdict, "sem_problems": r.problems, "sem_ms": r.ms})  # fmt: skip
    await tr.stop()
    err = [r for r in rows if r["label"] == "error"]
    ok = [r for r in rows if r["label"] == "ok"]
    unclear = [r for r in err if r["error_types"] == ["source_unclear"]]
    shown = lambda r: r["sem"] == "problem" or any(p.get("type") == "source_unclear" for p in r["sem_problems"])  # noqa: E731
    summary = {
        "model": model, "errors": len(err), "ok": len(ok),
        "caught_by_checks": sum(r["det"] for r in err),
        "caught_by_reviewer": sum(shown(r) for r in err),
        "caught_by_either": sum(r["det"] or shown(r) for r in err),
        "source_unclear_shown": f"{sum(shown(r) for r in unclear)}/{len(unclear)}",
        "false_alarms_checks": sum(r["det"] for r in ok),
        "false_alarms_reviewer": sum(r["sem"] == "problem" for r in ok),
        "reviewer_unusable": sum(r["sem"] == "unknown" for r in rows),
        "reviewer_ms_median": sorted(r["sem_ms"] for r in rows)[len(rows) // 2],
    }  # fmt: skip
    if out:
        out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    return {"summary": summary, "rows": rows}
