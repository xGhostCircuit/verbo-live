"""Timing-policy benchmark (step 12, S9): Wait-3 vs full sentence vs fixed thought grouping vs adaptive.

    python -m churchtranslate bench-interp trace.json --policies sentence,thought,adaptive,wait3 --out DIR

Every policy is replayed over the SAME recorded recognizer output (interp-trace) on the session audio clock.
Translation and voice times are REAL: each unit is translated by the local model (fast mode: the same prompt,
glossary and Scripture handling as live, no meaning review, so the policy is what differs) and spoken by
Silero; only the clock is simulated. One translator and one voice, in order, like the live pipeline.
Measured on an isolated GPU: live, the recognizer shares the GPU and translation was ~3x slower (BENCHMARKS.md).

Quality: the local meaning reviewer judges every unit (Wait-3: every whole sentence, its fragments joined).
The reviewer is known to make mistakes in both directions, so problems are listed for a human in review.md.
"""

from __future__ import annotations

import itertools
import json
import statistics
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation
from churchtranslate.settings.schema import SpeechSettings, TranslationSettings
from churchtranslate.translation.adaptive import AdaptiveGrouper
from churchtranslate.translation.service import _SENTENCE_END, ThoughtGrouper
from churchtranslate.tts.service import catch_up_rate

WAIT_K = 3  # Wait-3: a source word is translated once 3 more words have been heard
CHUNK = 3  # ... in chunks of at least 3 words (one model call per word would be ~3x more calls)


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(p * (len(xs) - 1)))], 2)


class Wait3:
    """Wait-k over committed words: releases words[: -k] in chunks; flushes at sentence end or a pause."""

    policy = "wait3"

    def __init__(self, session_id: str, hold_s: float) -> None:
        self.session_id, self.hold_s = session_id, hold_s
        self.pending: list[dict[str, Any]] = []
        self.sequence, self.sentence = 0, 0

    def _unit(self, words: list[dict[str, Any]], reason: str, now: float) -> ThoughtTranslation:
        t = ThoughtTranslation(session_id=self.session_id, sequence=self.sequence, source_segment_ids=[],
                               start_s=words[0]["start"], end_s=words[-1]["end"],
                               en_text=" ".join(w["text"].strip() for w in words))  # fmt: skip
        t.release = {"policy": self.policy, "reason": reason, "sentence": self.sentence, "words": len(words),
                     "waited_s": round(now - words[-1]["end"], 2), "word_ends": [w["end"] for w in words]}  # fmt: skip
        self.sequence += 1
        return t

    def word(self, w: dict[str, Any], now: float) -> list[ThoughtTranslation]:
        self.pending.append(w)
        if _SENTENCE_END.search(w["text"].strip()):
            out = [self._unit(self.pending, "sentence end", now)]
            self.pending, self.sentence = [], self.sentence + 1
            return out
        if len(self.pending) >= WAIT_K + CHUNK:
            chunk, self.pending = self.pending[:-WAIT_K], self.pending[-WAIT_K:]
            return [self._unit(chunk, f"wait-{WAIT_K}", now)]
        return []

    def tick(self, now: float, speech_pending: bool) -> list[ThoughtTranslation]:
        if self.pending and now - self.pending[-1]["end"] >= self.hold_s and not speech_pending:
            out = [self._unit(self.pending, "pause", now)]
            self.pending = []
            return out
        return []

    def flush(self, now: float) -> list[ThoughtTranslation]:
        out = [self._unit(self.pending, "end", now)] if self.pending else []
        self.pending = []
        return out


async def simulate(policy: str, trace: dict[str, Any], translate: Callable, speak: Callable,
                   voice_aware: bool = True) -> list[dict[str, Any]]:  # fmt: skip
    """Replay one policy. `translate(unit)` / `speak(ru, rate)` run the real model / voice and return measured
    seconds. The voice is simulated like SpeechService: one synthesis thread, one speaker, in order, catch-up speed
    (up to +10 %) when behind. The adaptive policy sees translator AND voice load, exactly as live."""
    cfg = TranslationSettings()
    speech = SpeechSettings()
    q: deque[ThoughtTranslation] = deque()
    st = {"free_at": 0.0, "now": 0.0, "synth_free": 0.0, "play_end": 0.0}
    rows: list[dict[str, Any]] = []

    def busy() -> bool:
        translator = bool(q) or st["now"] < st["free_at"]
        voice = voice_aware and any(r["play_start"] > st["now"] for r in rows[-4:])  # translated, not yet spoken
        return translator or voice

    if policy == "sentence":
        g: Any = ThoughtGrouper("bench", TranslationSettings(max_sentences=1, min_words=1))
        g.policy = "sentence"
    elif policy == "thought":
        g = ThoughtGrouper("bench", cfg)
    elif policy == "adaptive":
        g = AdaptiveGrouper("bench", cfg, busy=busy)
    elif policy == "wait3":
        g = Wait3("bench", cfg.hold_s)
    else:
        raise ValueError(policy)

    async def voice(u: ThoughtTranslation, start: float, finished: float) -> None:
        ru = u.ru_text or ""
        synth_start = max(finished, st["synth_free"])
        rate = catch_up_rate(speech.rate, max(0.0, synth_start - u.end_s), speech)
        synth_s, audio_s = await speak(ru, rate) if ru else (0.0, 0.0)
        st["synth_free"] = synth_start + synth_s
        play_start = max(st["synth_free"], st["play_end"])
        st["play_end"] = play_start + audio_s
        rows.append({"seq": u.sequence, "en": u.en_text, "ru": ru, "release": u.release,
                     "segment_ids": u.source_segment_ids,
                     "source_start": u.start_s, "source_end": u.end_s, "released_at": u.release["at"],
                     "translate_start": round(start, 3), "translated_at": round(finished, 3),
                     "translate_s": round(finished - start, 3), "synth_s": round(synth_s, 3), "rate": rate,
                     "audio_s": round(audio_s, 3), "play_start": round(play_start, 3),
                     "play_end": round(st["play_end"], 3), "flags": [f.code for f in u.flags],
                     "status": str(u.status)})  # fmt: skip

    async def pump(until: float) -> None:
        while q and st["free_at"] <= until:
            u = q.popleft()
            start = max(u.release["at"], st["free_at"])
            secs = await translate(u)
            st["free_at"] = start + secs
            await voice(u, start, st["free_at"])

    def put(units: list[ThoughtTranslation], now: float) -> None:
        for u in units:
            u.release["at"] = now
            q.append(u)

    events: list[tuple[float, int, Any]] = [(s[0], 1, s[1]) for s in trace["steps"]]
    if policy == "wait3":
        events += [(w["at"], 0, w) for w in trace["words"]]
    else:
        events += [(s["at"], 0, FinalTranscriptSegment.model_validate(s["segment"])) for s in trace["segments"]]
    events.sort(key=lambda e: (e[0], e[1]))
    for at, kind, item in events:
        await pump(at)
        st["now"] = at
        if kind == 0:
            put(g.word(item, at) if policy == "wait3" else g.add(item), at)
        else:
            put(g.tick(at, item), at)
        await pump(at)
    end = trace["audio_s"]
    st["now"] = end
    put(g.flush(end) if policy == "wait3" else g.flush(), end)
    await pump(float("inf"))
    return rows


def summarize(rows: list[dict[str, Any]], trace: dict[str, Any], words_by_unit: dict[int, list[float]]) -> dict:
    word_lag = [r["play_start"] - we for r in rows for we in words_by_unit.get(r["seq"], [r["source_end"]])]
    end_lag = [r["play_start"] - r["source_end"] for r in rows]
    gaps = [b["play_start"] - a["play_end"] for a, b in itertools.pairwise(rows)]
    return {
        "units": len(rows),
        "model_calls": len(rows),
        "words_per_unit": round(statistics.mean(len(r["en"].split()) for r in rows), 1) if rows else 0,
        "audio_s_per_unit": round(statistics.mean(r["audio_s"] for r in rows), 2) if rows else 0,
        "word_lag_s": {"p50": pct(word_lag, 0.5), "p95": pct(word_lag, 0.95), "max": pct(word_lag, 1.0)},
        "unit_end_lag_s": {"p50": pct(end_lag, 0.5), "p95": pct(end_lag, 0.95)},
        "release_wait_s": {"p50": pct([r["released_at"] - r["source_end"] for r in rows], 0.5)},
        "translate_s": {
            "p50": pct([r["translate_s"] for r in rows], 0.5),
            "p95": pct([r["translate_s"] for r in rows], 0.95),
        },
        "queue_wait_s": {"p95": pct([r["translate_start"] - r["released_at"] for r in rows], 0.95)},
        "voice_behind_at_end_s": round(rows[-1]["play_end"] - trace["audio_s"], 1) if rows else None,
        "silent_gaps_over_1s": sum(g > 1.0 for g in gaps),
        "check_flags": sum(len(r["flags"]) for r in rows),
        "failed": sum(r["status"] != "translated" for r in rows),
    }


async def run(trace_path: Path, policies: list[str], out: Path, model: str) -> None:
    from churchtranslate.translation.llama_cpp import build_translator, has_nvidia  # noqa: PLC0415
    from churchtranslate.translation.service import TranslationService  # noqa: PLC0415
    from churchtranslate.translation.verify import SemanticVerifier  # noqa: PLC0415
    from churchtranslate.tts.normalize import normalize_for_speech  # noqa: PLC0415
    from churchtranslate.tts.voices import BY_ID, build_engine  # noqa: PLC0415

    trace = json.loads(trace_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=180)
    await tr.start()
    voice = build_engine(BY_ID["silero-xenia"])
    voice.load()
    verifier = SemanticVerifier(tr)

    async def speak(ru: str, rate: float) -> tuple[float, float]:
        t0 = time.perf_counter()
        audio, sr = voice.synthesize(normalize_for_speech(ru), rate)
        return time.perf_counter() - t0, len(audio) / sr

    results: dict[str, Any] = {"trace": trace_path.name, "model": model, "voice": "silero-xenia",
                               "audio_s": trace["audio_s"], "policies": {}}  # fmt: skip
    seg_words = {s["segment"]["segment_id"]: [w["end_s"] for w in s["segment"]["words"]] for s in trace["segments"]}
    for policy in policies:
        svc = TranslationService(tr, TranslationSettings(verification_mode="fast"), _noop)

        async def translate(u: ThoughtTranslation, svc: TranslationService = svc) -> float:
            t0 = time.perf_counter()
            await svc._translate(u)  # noqa: SLF001 - the exact live translation path
            return time.perf_counter() - t0

        t0 = time.perf_counter()
        rows = await simulate(policy, trace, translate, speak)
        # end time of every source word in each unit (per-word delay until its Russian starts playing)
        by_unit = {r["seq"]: r["release"].get("word_ends") or [e for i in r["segment_ids"] for e in seg_words[i]]
                   for r in rows}  # fmt: skip
        judged = await judge(policy, rows, verifier)
        summary = summarize(rows, trace, by_unit) | judged["summary"]
        summary["bench_wall_s"] = round(time.perf_counter() - t0, 1)
        results["policies"][policy] = {"summary": summary, "rows": rows, "judged": judged["items"]}
        print(policy, json.dumps(summary, ensure_ascii=False), flush=True)
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    await tr.stop()
    (out / "review.md").write_text(review_sheet(results))


async def _noop(_t: ThoughtTranslation) -> None:
    return None


async def judge(policy: str, rows: list[dict[str, Any]], verifier: Any) -> dict[str, Any]:
    if policy == "wait3":  # judge whole sentences: their fragments joined, as a listener hears them
        groups: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(r["release"].get("sentence", r["seq"]), []).append(r)
        items = [{"en": " ".join(r["en"] for r in g), "ru": " ".join(r["ru"] for r in g), "units": len(g)}
                 for g in groups.values()]  # fmt: skip
    else:
        items = [{"en": r["en"], "ru": r["ru"], "units": 1} for r in rows]
    context: list[str] = []
    for it in items:
        res = await verifier.verify(it["en"], it["ru"], " ".join(context[-2:]))
        it["verdict"] = res.verdict
        it["problems"] = res.problems
        context.append(it["en"])
    n = len(items)
    problem = sum(i["verdict"] == "problem" for i in items)
    words = sum(len(i["en"].split()) for i in items)
    return {"items": items, "summary": {"judged_items": n, "reviewer_problems": problem,
            "reviewer_problems_per_100_words": round(100 * problem / max(words, 1), 2),
            "reviewer_unknown": sum(i["verdict"] == "unknown" for i in items)}}  # fmt: skip


def review_sheet(results: dict[str, Any]) -> str:
    note = "The local reviewer flagged these. It is sometimes wrong: a bilingual person should confirm."
    lines = [f"# Timing policies — reviewer problems ({results['trace']})", "", note, ""]
    for policy, data in results["policies"].items():
        lines += [f"## {policy}", ""]
        for it in data["judged"]:
            if it["verdict"] == "problem":
                why = "; ".join(p.get("explanation", str(p)) for p in it["problems"])
                lines += [f"- **EN:** {it['en']}", f"  **RU:** {it['ru']}", f"  **Reviewer:** {why}", ""]
    return "\n".join(lines)
