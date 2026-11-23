"""Command line: `churchtranslate serve | hardware | devices | transcribe | bench`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn  # noqa: PLC0415

    from churchtranslate.api.app import create_app, operator_token  # noqa: PLC0415

    token = operator_token()
    url = f"http://127.0.0.1:{args.port}/#token={token}"
    # The token grants operator control: show it only to a person at a terminal, never in a log file.
    if sys.stdout.isatty():
        print(f"ChurchTranslate Pro operator console: {url}")
    else:
        print(f"ChurchTranslate Pro operator console on http://127.0.0.1:{args.port}/ (token not logged)")
    if not args.no_browser:
        webbrowser.open(url)
    from churchtranslate import logsafe  # noqa: PLC0415

    app = create_app(token)
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="info")
    server = uvicorn.Server(config)  # uvicorn configures its loggers here; filters must be added after
    logsafe.install()
    from churchtranslate.paths import data_dir  # noqa: PLC0415

    logsafe.file_log(data_dir() / "logs")
    from churchtranslate import update  # noqa: PLC0415

    update.on_restart(lambda: setattr(server, "should_exit", True))
    server.run()
    if update.RESTART.is_set():  # "Restart now" after an update: the desktop app starts the engine again
        sys.exit(update.RESTART_EXIT_CODE)


def cmd_app(args: argparse.Namespace) -> None:
    from churchtranslate.launcher import run  # noqa: PLC0415

    sys.exit(run(args.port))


def cmd_hardware(_args: argparse.Namespace) -> None:
    from churchtranslate.hardware.detect import default_asr, detect_hardware  # noqa: PLC0415

    hw = detect_hardware()
    out = hw.model_dump(mode="json")
    out["asr_default"] = dict(zip(("provider", "model"), default_asr(hw), strict=True))
    print(json.dumps(out, indent=2))


def cmd_doctor(args: argparse.Namespace) -> None:
    from churchtranslate.doctor import run  # noqa: PLC0415

    rep = run(Path(args.out), bench=not args.quick, audio_path=Path(args.audio) if args.audio else None,
              sentences=args.sentences, fetch=args.download, audio_seconds=args.audio_seconds)  # fmt: skip
    raise SystemExit(0 if rep["summary"]["ok"] else 1)


def cmd_soak(args: argparse.Namespace) -> None:
    from churchtranslate.soak import main as soak  # noqa: PLC0415

    out = Path(args.out or f"../data/eval/soak/{time.strftime('%Y%m%d-%H%M%S')}")
    r = soak(
        [Path(a) for a in args.audio], args.minutes, out, args.phones, not args.no_faults, args.direction, args.style
    )
    raise SystemExit(0 if r["passed"] else 1)


def cmd_devices(_args: argparse.Namespace) -> None:
    from churchtranslate.audio.devices import enumerate_input_devices  # noqa: PLC0415

    for d in enumerate_input_devices():
        print(json.dumps(d.model_dump(mode="json")))


async def _transcribe(
    path: Path, provider_name: str | None, model: str | None, language: str = "en", vocabulary: str | None = None
) -> dict:
    import numpy as np  # noqa: PLC0415
    import soxr  # noqa: PLC0415

    from churchtranslate.asr.base import ASR_SAMPLE_RATE  # noqa: PLC0415
    from churchtranslate.asr.providers import build_provider  # noqa: PLC0415
    from churchtranslate.asr.streaming import StreamingTranscriber  # noqa: PLC0415
    from churchtranslate.audio.sources import FileSource  # noqa: PLC0415
    from churchtranslate.hardware.detect import default_asr, detect_hardware  # noqa: PLC0415
    from churchtranslate.settings.schema import AsrSettings  # noqa: PLC0415

    if not provider_name or not model:
        provider_name, model = default_asr(detect_hardware())
    provider = build_provider(provider_name, model, language)
    t0 = time.perf_counter()
    provider.load()
    load_s = time.perf_counter() - t0
    segments = []

    async def on_delta(_d: object) -> None:
        return None

    async def on_seg(s: object) -> None:
        segments.append(s)

    ex = ThreadPoolExecutor(1)
    asr_settings = AsrSettings.model_validate({"language": language})
    if vocabulary is not None:  # benchmark: compare vocabulary hints
        key = "vocabulary_prompt_ru" if language == "ru" else "vocabulary_prompt"
        asr_settings = asr_settings.model_copy(update={key: vocabulary})
    tr = StreamingTranscriber(provider, asr_settings, "cli", -50.0, on_delta, on_seg, ex)
    src = FileSource(path, realtime=False)
    rs = soxr.ResampleStream(src.sample_rate, ASR_SAMPLE_RATE, 1, dtype="float32") if src.sample_rate != 16000 else None
    t0 = time.perf_counter()
    async for f in src.frames():
        mono = f.data.mean(axis=1).astype(np.float32)
        tr.feed(rs.resample_chunk(mono) if rs else mono)
        while tr.due():
            await tr.step()
    await tr.finish()
    wall = time.perf_counter() - t0
    return {
        "provider": provider_name, "model": model, "language": language, "audio_s": round(tr.received_s, 2),
        "vocabulary": asr_settings.prompt_for_language(), "loops_rejected": tr.stats.loops_rejected,
        "model_load_s": round(load_s, 2), "processing_wall_s": round(wall, 2),
        "streaming_rtf": round(wall / max(tr.received_s, 1e-9), 3),
        "passes": tr.stats.passes, "avg_pass_ms": round(tr.stats.avg_inference_ms, 1),
        "segments": [{"seq": s.sequence, "start": s.start_s, "end": s.end_s, "text": s.verbatim_text,
                      "commit_lag_ms": s.latency_ms.get("asr_commit_lag")} for s in segments],
    }  # fmt: skip


def cmd_transcribe(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            asyncio.run(_transcribe(Path(args.file), args.provider, args.model, args.language, args.vocabulary_prompt)),
            indent=2,
            ensure_ascii=False,
        )
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from churchtranslate.evaluate import evaluate  # noqa: PLC0415

    out = evaluate(
        Path(args.file),
        Path(args.streaming),
        Path(args.reference) if args.reference else None,
        args.model,
        args.language,
    )
    print(out["summary"])
    print(json.dumps(out["streaming"]))
    for p in out["report"]["passages"]:
        print(f"  [{p['kind']} {p['words']}w] ...{p['context']}...")


def cmd_bench_translate(args: argparse.Namespace) -> None:
    from churchtranslate.translation.bench import run  # noqa: PLC0415

    asyncio.run(run([m.strip() for m in args.models.split(",") if m.strip()], Path(args.fixture), Path(args.out)))


def cmd_bench_pipeline(args: argparse.Namespace) -> None:
    from churchtranslate.translation.bench import bench_pipeline  # noqa: PLC0415

    passages = json.loads(Path(args.fixture).read_text())["passages"]
    res = asyncio.run(bench_pipeline(args.model, passages, args.mode))
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))


def cmd_bench_ru_en(args: argparse.Namespace) -> None:
    from churchtranslate.translation.ru_en_bench import run  # noqa: PLC0415

    res = asyncio.run(run(Path(args.streaming), Path(args.out), args.model, args.speed, args.english_bible))
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_verify_eval_ru_en(args: argparse.Namespace) -> None:
    from churchtranslate.translation.ru_en_bench import verify_eval  # noqa: PLC0415

    res = asyncio.run(verify_eval(args.model, Path(args.fixture), Path(args.out) if args.out else None))
    print(json.dumps(res["summary"], indent=2))
    for r in res["rows"]:
        caught = r["det"] or r["sem"] == "problem" or any(p.get("type") == "source_unclear" for p in r["sem_problems"])
        if (r["label"] == "error") != caught or (r["label"] == "ok" and r["sem"] == "problem"):
            kind = "MISSED     " if r["label"] == "error" else "FALSE ALARM"
            print(f"  {kind} [{r['note'][:40]}] {r['en'][:70]} | {r['det_flags']} {r['sem']} {r['sem_problems'][:1]}")


def cmd_interp_trace(args: argparse.Namespace) -> None:
    from churchtranslate.interp.trace import record_trace  # noqa: PLC0415

    res = asyncio.run(record_trace(Path(args.file), args.start, args.minutes))
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False))
    print(f"{len(res['segments'])} sentences, {len(res['words'])} words, {res['audio_s']} s audio, {res['wall_s']} s")


def cmd_bench_interp(args: argparse.Namespace) -> None:
    from churchtranslate.interp.bench import run  # noqa: PLC0415

    asyncio.run(run(Path(args.trace), [p.strip() for p in args.policies.split(",")], Path(args.out), args.model))


def cmd_bench_expressive(args: argparse.Namespace) -> None:
    from churchtranslate.prosody.bench import run  # noqa: PLC0415

    res = asyncio.run(run(Path(args.trace), Path(args.step12), Path(args.wav), Path(args.out), args.n))
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))


def cmd_verify_eval(args: argparse.Namespace) -> None:
    from churchtranslate.translation.verify_eval import run  # noqa: PLC0415

    res = asyncio.run(run(args.model, Path(args.fixture), Path(args.out) if args.out else None))
    print(json.dumps(res["summary"], indent=2))
    for r in res["rows"]:
        if (r["label"] == "error") != (r["sem"] == "problem"):
            kind = "MISSED " if r["label"] == "error" else "FALSE ALARM"
            print(f"  {kind} [{r['origin']}] {r['en'][:70]} | {r['sem']} {r['sem_problems'][:1]}")


def cmd_import_bible(args: argparse.Namespace) -> None:
    from churchtranslate.bible.english import imported_db  # noqa: PLC0415
    from churchtranslate.bible.importer import import_bible  # noqa: PLC0415

    rep = import_bible(args.file, args.edition, args.permission)
    print(f"Imported {rep.verses} verses from {rep.books} books into {imported_db(args.edition)}")
    if rep.chapters_short:
        print(f"{len(rep.chapters_short)} chapters have fewer verses than English numbering (verses this edition "
              f"leaves out, e.g. Matthew 17:21): {', '.join(rep.chapters_short)}")  # fmt: skip


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="churchtranslate")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="Run the operator console (default)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    ap = sub.add_parser("app", help="Open ChurchTranslate in its own window (installed Windows copy)")
    ap.add_argument("--port", type=int, default=8765)
    sub.add_parser("hardware", help="Print detected hardware and recommended profile")
    sub.add_parser("devices", help="List audio input devices")
    sk = sub.add_parser("soak", help="Full-service reliability run of the real app with failures injected")
    sk.add_argument("audio", nargs="+", help="recordings, joined and repeated to --minutes")
    sk.add_argument("--minutes", type=float, default=120.0)
    sk.add_argument("--phones", type=int, default=6, help="simulated listener phones")
    sk.add_argument("--no-faults", action="store_true")
    sk.add_argument(
        "--direction",
        choices=["en-ru", "ru-en"],
        default="en-ru",
        help="ru-en: a Russian sermon interpreted into English (step RE8/RE11)",
    )
    sk.add_argument(
        "--style",
        choices=["natural", "expressive", "studio"],
        default="natural",
        help="voice speaking style (step RE9 compares them)",
    )
    sk.add_argument("--out")
    dr = sub.add_parser("doctor", help="Check this computer and measure the AI; writes a report (Windows test kit)")
    dr.add_argument("--out", default="churchtranslate-report.json")
    dr.add_argument("--quick", action="store_true", help="checks only, no speed measurements")
    dr.add_argument("--audio", help="a real recording for the speech test (default: the synthetic fixture)")
    dr.add_argument("--audio-seconds", type=float, default=180.0, help="how much of --audio (from 10 min in)")
    dr.add_argument("--sentences", type=int, default=12, help="sermon sentences to translate")
    dr.add_argument("--download", action="store_true", help="first download the recommended models if missing")
    t = sub.add_parser("transcribe", help="Streaming-transcribe a recording and report timing (benchmark)")
    t.add_argument("file")
    t.add_argument("--provider")
    t.add_argument("--model")
    t.add_argument("--language", choices=["en", "ru"], default="en", help="language spoken in the recording")
    t.add_argument("--vocabulary-prompt", help="override the vocabulary hint (benchmark comparison)")
    e = sub.add_parser("evaluate", help="Compare a streaming run with a batch reference (omissions/duplicates)")
    e.add_argument("file")
    e.add_argument("--streaming", required=True, help="JSON written by `transcribe`")
    e.add_argument("--reference", help="cached batch reference JSON (created if missing)")
    e.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    e.add_argument("--language", choices=["en", "ru"], default="en", help="language spoken in the recording")
    b = sub.add_parser("bench-translate", help="Benchmark local translation models on sermon passages")
    b.add_argument("--models", required=True, help="comma-separated repos (MLX; GGUF repos = llama.cpp)")
    b.add_argument("--fixture", default="tests/fixtures/sermon_20261104_eval.json")
    b.add_argument("--out", default="../data/eval/translation")
    bp = sub.add_parser("bench-pipeline", help="Translation + verification over sermon passages")
    bp.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    bp.add_argument("--mode", default="balanced", choices=["fast", "balanced", "maximum"])
    bp.add_argument("--fixture", default="tests/fixtures/sermon_20261104_eval.json")
    bp.add_argument("--out", default="../data/eval/pipeline_balanced.json")
    br = sub.add_parser("bench-ru-en", help="Russian → English translation over a recorded Russian transcript")
    br.add_argument("streaming", help="JSON from `transcribe --language ru`")
    br.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    br.add_argument("--out", default="../data/eval/ru_en_re2")
    br.add_argument("--speed", type=float, default=1.0, help="1 = live pace (default), 0 = all at once")
    br.add_argument("--english-bible", default="esv", choices=["esv", "kjv"])
    ve = sub.add_parser("verify-eval-ru-en", help="Measure Russian → English checks + reviewer on the labeled set")
    ve.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    ve.add_argument("--fixture", default="tests/fixtures/verification_cases_ru_en.json")
    ve.add_argument("--out", default="../data/eval/ru_en_re3/verify_eval.json")
    ib = sub.add_parser("import-bible", help="Import the church's own Bible (ESV PDF) for Russian → English")
    ib.add_argument("file", type=Path)
    ib.add_argument("--edition", default="esv", choices=["esv"])
    ib.add_argument("--permission", required=True, help="Who allowed this church to use this Bible, e.g. 'owner'")
    it = sub.add_parser("interp-trace", help="Record real recognizer output + timing for the timing benchmark")
    it.add_argument("file")
    it.add_argument("--start", type=float, default=0.0, help="seconds into the recording")
    it.add_argument("--minutes", type=float, default=12.0)
    it.add_argument("--out", required=True)
    bi = sub.add_parser("bench-interp", help="Compare timing policies (Wait-3, sentence, thought, adaptive)")
    bi.add_argument("trace")
    bi.add_argument("--policies", default="sentence,thought,adaptive,wait3")
    bi.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    bi.add_argument("--out", required=True)
    be = sub.add_parser("bench-expressive", help="Plain vs expressive Russian voice on real sermon sentences")
    be.add_argument("trace")
    be.add_argument("step12", help="results.json of bench-interp (adaptive rows)")
    be.add_argument("wav", help="the sermon recording the trace was made from")
    be.add_argument("--n", type=int, default=30)
    be.add_argument("--out", required=True)
    ve = sub.add_parser("verify-eval", help="Measure translation verification on the labeled set")
    ve.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    ve.add_argument("--fixture", default="tests/fixtures/verification_cases.json")
    ve.add_argument("--out", default="../data/eval/verification_eval.json")
    args = p.parse_args()
    if args.cmd and args.cmd != "serve":
        os.environ.setdefault("CT_ALLOW_AUTO_DOWNLOAD", "1")  # developer benchmarks may fetch what they test
    {
        "serve": cmd_serve,
        "hardware": cmd_hardware,
        "devices": cmd_devices,
        "doctor": cmd_doctor,
        "soak": cmd_soak,
        "transcribe": cmd_transcribe,
        "evaluate": cmd_evaluate,
        "app": cmd_app,
        "bench-translate": cmd_bench_translate,
        "verify-eval": cmd_verify_eval,
        "bench-pipeline": cmd_bench_pipeline,
        "bench-ru-en": cmd_bench_ru_en,
        "verify-eval-ru-en": cmd_verify_eval_ru_en,
        "interp-trace": cmd_interp_trace,
        "bench-interp": cmd_bench_interp,
        "bench-expressive": cmd_bench_expressive,
        "import-bible": cmd_import_bible,
    }.get(args.cmd or "serve", cmd_serve)(args if args.cmd else p.parse_args(["serve"]))
    sys.exit(0)


if __name__ == "__main__":
    main()
