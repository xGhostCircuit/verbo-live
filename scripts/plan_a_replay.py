"""Replay a recorded sermon through Plan A (GPT-Live, OpenAiVoice) offline, in real time, and measure
mid-sentence pauses, repeats and delay. Does not touch the running app (no HTTP, no settings, own output dir).

  backend/.venv/bin/python scripts/plan_a_replay.py run --prompt old --start 0 --dur 240 --out DIR/old
  backend/.venv/bin/python scripts/plan_a_replay.py run --prompt new ...           (current live_prompts.py)
  backend/.venv/bin/python scripts/plan_a_replay.py run --prompt-file my_prompt.py  (module with instructions())
  backend/.venv/bin/python scripts/plan_a_replay.py analyze DIR/old DIR/new

Uses PAID OpenAI audio (dur + ~10 s per run). Outputs per run: events.jsonl (every OpenAI event, rel. time),
frames.npz (every 20 ms speaker frame: L loud / Q model silence / U nothing received / S skipped by catch-up),
phrases.jsonl (phone clips), text_tags.jsonl, played.wav (what the speaker got), meta.json; analyze adds analysis.json.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("PLAN_A_BACKEND") or str(ROOT / "backend"))  # sandbox copy for fixes

from churchtranslate.paid import keys, live_prompts, openai_voice  # noqa: E402
from churchtranslate.paid.openai_voice import FRAME, OUT_RATE, SILENT_OUT, OpenAiVoice, StreamOut  # noqa: E402

DEFAULT_AUDIO = ROOT / "data/eval/live_2026-11-22/audio_005.flac"
T0 = 0.0


def now() -> float:
    return time.monotonic() - T0


def feed24(v: OpenAiVoice, a: np.ndarray) -> None:
    """OpenAiVoice.feed for audio already at 24 kHz (experiment: wideband input, no 16 kHz resample)."""
    if v._stopping:  # noqa: SLF001
        return
    v._fed_s += len(a) / OUT_RATE  # noqa: SLF001
    if len(a):
        v._recent_rms = 0.8 * v._recent_rms + 0.2 * float(np.sqrt(np.mean(np.square(a))))  # noqa: SLF001
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    v._pending = np.concatenate([v._pending, pcm])  # noqa: SLF001
    if v._conn is None:  # noqa: SLF001
        keep = int(openai_voice.START_BUFFER_S * OUT_RATE) if v._first else openai_voice.CHUNK  # noqa: SLF001
        if len(v._pending) > keep:  # noqa: SLF001
            v._pending = v._pending[-keep:]  # noqa: SLF001
    v._wake.set()  # noqa: SLF001


class InputLevel:
    """Experiment (b): a quiet mixer feed (-45 dBFS speech) brought to phone-mic level for OpenAI. Slow gain from the
    loud parts of the last 8 s (95th percentile of 100 ms levels -> TARGET), at most 3 dB per 100 ms, only when the
    window looks like speech with pauses; silence is never gated or lifted on its own; soft peak limit."""

    BLOCK, WINDOW, TARGET, MAX_DB, STEP = 1600, 80, -18.0, 40.0, 3.0

    def __init__(self) -> None:
        from collections import deque  # noqa: PLC0415

        self.levels: deque[float] = deque(maxlen=self.WINDOW)
        self.gain_db = 0.0
        self.part = np.zeros(0, np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        before = self.gain_db
        self.part = np.concatenate([self.part, x.astype(np.float32)])
        while len(self.part) >= self.BLOCK:
            b, self.part = self.part[: self.BLOCK], self.part[self.BLOCK :]
            rms = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
            self.levels.append(20 * np.log10(rms) if rms > 1e-9 else -120.0)
            if len(self.levels) >= 10:
                lv = np.array(self.levels)
                p95, p10 = float(np.percentile(lv, 95)), float(np.percentile(lv, 10))
                want = float(np.clip(self.TARGET - p95, 0.0, self.MAX_DB)) if p95 - p10 >= 15 and p95 > -90 else 0.0
                self.gain_db += float(np.clip(want - self.gain_db, -self.STEP, self.STEP))
        g = np.linspace(10 ** (before / 20), 10 ** (self.gain_db / 20), len(x), dtype=np.float32)
        y = x.astype(np.float32) * g
        return (np.tanh(y * 1.1) / np.tanh(1.1)).astype(np.float32) if float(np.max(np.abs(y), initial=0)) > 0.9 else y


class FakeUsage:
    def add_openai_audio(self, seconds: float, per_min: float = 0.0) -> None:
        pass

    def this_month_usd(self) -> float:
        return 0.0


class PacedStream:
    """A pretend speaker: blocks like a real device (real time), keeps what was played."""

    def __init__(self, sink: list[np.ndarray]) -> None:
        self.sink, self.next = sink, time.monotonic()

    def write(self, data: np.ndarray) -> None:
        self.sink.append(np.asarray(data, np.float32).reshape(-1).copy())
        self.next = max(self.next + len(data) / OUT_RATE, time.monotonic() - 0.2)
        time.sleep(max(0.0, self.next - time.monotonic()))

    def close(self) -> None:
        pass


class RecOut(StreamOut):
    """StreamOut that records, per 20 ms loop step, what the speaker got (same logic as the app)."""

    def __init__(self, *a, **kw) -> None:  # noqa: ANN002, ANN003
        super().__init__(*a, **kw)
        self.rec: list[tuple[float, str, int]] = []  # (time, L/Q/U/S, played position after pop)
        self.text_tags: list[tuple[float, int, str]] = []

        self.arrivals: list[tuple[float, int]] = []  # (time, received samples after this delta)
        self.raw: list[np.ndarray] = []
        self.steps: list[tuple[float, str, str, int]] = []  # speaker steps (fixed code): time, L/Q/W, end, played

    def text(self, delta: str) -> None:
        self.text_tags.append((now(), self.received, delta))
        super().text(delta)

    def write(self, pcm: np.ndarray) -> None:
        super().write(pcm)
        self.arrivals.append((now(), self.received))
        self.raw.append(np.asarray(pcm, np.int16).copy())

    def _step_out(self):  # noqa: ANN202 - only in the fixed StreamOut (hold modes)
        f, loud = super()._step_out()  # type: ignore[misc]
        self.steps.append((now(), "L" if loud else ("Q" if f is not None else "W"), self._spoken_end,
                           self.played // FRAME - 1 if f is not None else -1))
        return f, loud

    def _next(self):  # noqa: ANN202
        f = super()._next()
        if f is None:
            self.rec.append((now(), "U", self.played))
            return f
        loud = float(np.sqrt(np.mean(f.astype(np.float32) ** 2))) >= SILENT_OUT
        if loud:
            kind = "L"
        else:  # mirrors StreamOut._run's catch-up skip (silent_run is incremented by _track right after)
            skip = self.waiting_s > openai_voice.CATCH_UP_S and (self._silent_run + 1) * FRAME / OUT_RATE > 0.3
            kind = "S" if skip else "Q"
        self.rec.append((now(), kind, self.played))
        return f


class WsProxy:
    def __init__(self, ws, log) -> None:  # noqa: ANN001
        self.ws, self.log = ws, log

    async def send(self, msg: str) -> None:
        e = json.loads(msg)
        if e.get("type", "").endswith("append"):
            self.log({"dir": "out", "type": e["type"], "samples": len(base64.b64decode(e["audio"])) // 2})
        else:
            self.log({"dir": "out", **e})
        await self.ws.send(msg)

    async def close(self) -> None:
        await self.ws.close()

    def __aiter__(self):  # noqa: ANN204
        return self._iter()

    async def _iter(self):  # noqa: ANN202
        async for msg in self.ws:
            e = json.loads(msg)
            if e.get("type") == "session.output_audio.delta":
                self.log({"dir": "in", "type": e["type"], "samples": len(base64.b64decode(e["delta"])) // 2})
            else:
                self.log({"dir": "in", **{k: v for k, v in e.items() if k != "session"}})
            yield msg


def load_audio(path: Path, start: float, dur: float) -> np.ndarray:
    try:
        a, sr = sf.read(str(path), dtype="float32", start=int(start * 16000), frames=int(dur * 16000))
    except Exception:  # noqa: BLE001 - file still open for writing: decode with ffmpeg
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", str(path), "-f",
                              "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
        a, sr = np.frombuffer(raw, np.float32), 16000
    assert sr == 16000
    return a.reshape(-1) if a.ndim == 1 else a.mean(axis=1)


async def live_feed(v: OpenAiVoice, args: argparse.Namespace, out_dir: Path) -> float:
    import queue  # noqa: PLC0415

    import sounddevice as sd  # noqa: PLC0415
    import soxr  # noqa: PLC0415

    dev = next(i for i, d in enumerate(sd.query_devices()) if args.input_device in d["name"] and d["max_input_channels"])
    rate = int(sd.query_devices(dev)["default_samplerate"])
    q: queue.Queue[np.ndarray] = queue.Queue()
    ch = args.channel

    def cb(indata, frames, t, status) -> None:  # noqa: ANN001, ARG001
        q.put(indata[:, ch].copy())

    rs = soxr.ResampleStream(rate, 16000, 1, dtype="float32")
    kept: list[np.ndarray] = []
    nch = max(ch + 1, 1)
    end = time.monotonic() + args.dur
    with sd.InputStream(device=dev, samplerate=rate, channels=nch, dtype="float32", blocksize=rate // 10,
                        callback=cb):
        while time.monotonic() < end:
            await asyncio.sleep(0.05)
            while not q.empty():
                a = rs.resample_chunk(q.get_nowait())
                if len(a):
                    kept.append(a)
                    v.feed(a)
    for _ in range(int(args.tail / 0.2)):  # let it finish: silence, in real time
        v.feed(np.zeros(3200, np.float32))
        await asyncio.sleep(0.2)
    src = np.concatenate(kept) if kept else np.zeros(0, np.float32)
    sf.write(out_dir / "input.wav", src, 16000, subtype="PCM_16")
    return len(src) / 16000


def use_prompt(prompt: str, prompt_file: str | None, target: str = "en") -> str:
    if prompt_file:
        ns: dict = {}
        exec(compile(Path(prompt_file).read_text(), prompt_file, "exec"), ns)  # noqa: S102
    elif prompt == "old":
        src = subprocess.run(["git", "show", "HEAD:backend/churchtranslate/paid/live_prompts.py"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        ns = {}
        exec(compile(src, "live_prompts@HEAD", "exec"), ns)  # noqa: S102
    else:
        return live_prompts.instructions(target)
    live_prompts.instructions = ns["instructions"]  # openai_voice reads it as live_prompts.instructions(...)
    return ns["instructions"](target)


async def run(args: argparse.Namespace) -> None:
    global T0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    instr = use_prompt(args.prompt, args.prompt_file, args.target)
    audio = None if args.input_device else load_audio(Path(args.audio), args.start, args.dur)
    if args.wide:  # experiment: the source at 24 kHz straight to OpenAI (no 16 kHz band limit)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(args.start), "-t", str(args.dur), "-i", args.audio,
                              "-f", "f32le", "-ac", "1", "-ar", "24000", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, np.float32).copy()
    key = keys.load("openai")
    assert key, "no OpenAI key"
    ev_f = (out_dir / "events.jsonl").open("w", encoding="utf-8")

    def log(d: dict) -> None:
        ev_f.write(json.dumps({"t": round(now(), 3), **d}, ensure_ascii=False) + "\n")

    async def connect(url: str, k: str):  # noqa: ANN202
        return WsProxy(await openai_voice._default_connect(url, k), log)  # noqa: SLF001

    played: list[np.ndarray] = []
    phrases: list[dict] = []

    def on_phrase(p) -> None:  # noqa: ANN001
        phrases.append({"t_end": round(now(), 3), "started": p.started_at, "dur": round(p.duration_s, 3),
                        "text": p.text})

    out = RecOut(lambda: [0], lambda: 1.0, lambda: False, lambda: False, on_phrase,
                 open_stream=lambda i: (PacedStream(played), OUT_RATE))

    async def on_state(s: str) -> None:
        log({"dir": "state", "state": s})

    v = OpenAiVoice(key, args.target, out, FakeUsage(), lambda: 1e9, on_state, out_dir / "voice_log.jsonl", connect=connect)
    T0 = time.monotonic()
    wall0 = time.time()
    v.start()
    step = int(0.2 * 16000)
    level = InputLevel() if args.level else None
    if audio is not None:
        rate = OUT_RATE if args.wide else 16000
        step = int(0.2 * rate)
        tail = np.zeros(int(args.tail * rate), np.float32)
        feed = np.concatenate([audio, tail])
        t_next = time.monotonic()
        for i in range(0, len(feed), step):
            x = level.process(feed[i : i + step]) if level else feed[i : i + step]
            feed24(v, x) if args.wide else v.feed(x)
            t_next += step / rate
            await asyncio.sleep(max(0.0, t_next - time.monotonic()))
    else:  # shadow of the live service: the church input, shared with the app (never played anywhere)
        got = await live_feed(v, args, out_dir)
        args.audio, args.start, args.dur = str(out_dir / "input.wav"), 0.0, got
    audio_t0 = v._conn.audio_t0 if v._conn else None  # noqa: SLF001
    await v.stop()
    ev_f.close()
    rec = out.rec
    if out.raw:
        sf.write(out_dir / "received.wav", np.concatenate(out.raw), OUT_RATE, subtype="PCM_16")
        np.savez_compressed(out_dir / "arrivals.npz", t=np.array([a[0] for a in out.arrivals]),
                            pos=np.array([a[1] for a in out.arrivals]))
    if out.steps:
        st = out.steps
        np.savez_compressed(out_dir / "steps.npz", t=np.array([x[0] for x in st]), kind=np.array([x[1] for x in st]),
                            end=np.array([x[2] or "_" for x in st]), idx=np.array([x[3] for x in st]))
    np.savez_compressed(out_dir / "frames.npz", t=np.array([r[0] for r in rec]), kind=np.array([r[1] for r in rec]),
                        pos=np.array([r[2] for r in rec]))
    with (out_dir / "phrases.jsonl").open("w", encoding="utf-8") as f:
        for p in phrases:
            p["started"] = round(p["started"] - wall0, 3)
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (out_dir / "text_tags.jsonl").open("w", encoding="utf-8") as f:
        for t, pos, d in out.text_tags:
            f.write(json.dumps({"t": round(t, 3), "pos": pos, "d": d}, ensure_ascii=False) + "\n")
    if played:
        sf.write(out_dir / "played.wav", np.concatenate(played) / openai_voice.HEADROOM, OUT_RATE, subtype="PCM_16")
    meta = {"audio": str(args.audio), "start": args.start, "dur": args.dur, "tail": args.tail, "prompt": args.prompt,
            "prompt_file": args.prompt_file, "instructions": instr, "audio_t0": audio_t0, "wall0": wall0,
            "PHRASE_GAP_S": openai_voice.PHRASE_GAP_S, "PHRASE_MAX_S": openai_voice.PHRASE_MAX_S,
            "CATCH_UP_S": openai_voice.CATCH_UP_S}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print("done", out_dir)


# ---------------------------------------------------------------------------------------------- analysis
ANCHORS = {  # EN stem -> RU stem
    "paul": ("paul", "павел"), "god": ("god", "бог"), "christ": ("christ", "христ"), "jesus": ("jesus", "иисус"),
    "abraham": ("abraham", "авраам"), "israel": ("israel", "израил"), "law": ("law", "закон"),
    "sin": ("sin", "грех"), "death": ("death", "смерт"), "chapter": ("chapter", "глав"), "verse": ("verse", "стих"),
    "jew": ("jew", "иуде"), "gentile": ("gentile", "язычни"), "pagan": ("pagan", "язычес"), "lord": ("lord", "господ"),
    "spirit": ("spirit", "дух"), "grace": ("grace", "благодат"), "love": ("lov", "любв"), "creator": ("creator", "творц"),
    "justif": ("justif", "оправд"), "righteous": ("righteous", "праведн"), "romans": ("roman", "римлян"),
    "gospel": ("gospel", "благовест"), "church": ("church", "церк"), "brother": ("brother", "брат"),
    "mercy": ("merc", "милосерд"), "promise": ("promise", "обетов"), "world": ("world", "мир"),
}


def _words(s: str) -> list[str]:
    return re.findall(r"[\w’'-]+", s.lower())


def source_pauses(a: np.ndarray, min_s: float = 0.8) -> list[tuple[float, float]]:
    fr = 320  # 20 ms
    n = len(a) // fr
    rms = np.sqrt(np.mean(a[: n * fr].reshape(n, fr) ** 2, axis=1))
    thr = max(0.004, float(np.percentile(rms, 20)) * 1.8)
    quiet = rms < thr
    out, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * 0.02 >= min_s:
                out.append((i * 0.02, j * 0.02))
            i = j
        else:
            i += 1
    return out


def analyze_one(d: Path) -> dict:
    meta = json.loads((d / "meta.json").read_text())
    ev = [json.loads(x) for x in (d / "events.jsonl").open(encoding="utf-8")]
    fr = np.load(d / "frames.npz")
    ft, fk, fpos = fr["t"], fr["kind"], fr["pos"]
    tags = [json.loads(x) for x in (d / "text_tags.jsonl").open(encoding="utf-8")]
    phrases = [json.loads(x) for x in (d / "phrases.jsonl").open(encoding="utf-8")]

    # play time of a received-sample position: first frame whose played position reaches it
    def play_time(pos: int) -> float:
        i = int(np.searchsorted(fpos, max(pos, FRAME), side="left"))
        valid = fk != "U"
        while i < len(fpos) and not valid[i]:
            i += 1
        return float(ft[min(i, len(ft) - 1)])

    # EN words with play time (end of word), and the full text
    en: list[tuple[str, float]] = []
    buf, buf_pos = "", 0
    for tg in tags:
        buf += tg["d"]
        buf_pos = tg["pos"]
        parts = re.split(r"(\s+)", buf)
        while len(parts) > 2:
            w = parts.pop(0)
            parts.pop(0)
            if w:
                en.append((w, play_time(buf_pos)))
        buf = "".join(parts)
    if buf.strip():
        en.append((buf.strip(), play_time(buf_pos)))
    en_text = " ".join(w for w, _ in en)
    # RU heard words with source time
    ru: list[tuple[str, float]] = []
    part, last_end = "", 0.0
    for e in ev:
        if e.get("type") == "session.input_transcript.delta":
            part += e.get("delta", "")
            # end_ms runs 6-20 % faster than the audio really sent (measured 2026-11-22): use arrival time instead
            # (heard words arrive ~0.5 s after the audio that holds them)
            last_end = e["t"] - 0.5
            *done, part = part.split(" ")
            ru += [(w, last_end) for w in done if w]
    if part:
        ru.append((part, last_end))
    ratio = len(ru) / max(1, len(en))
    # (a) delay at EN sentence ends: proportional mapping EN word i -> RU word round(i*ratio)
    delays = []
    for i, (w, tp) in enumerate(en):
        if w.rstrip("\"'”’»)")[-1:] in ".!?":
            j = min(len(ru) - 1, round((i + 1) * ratio) - 1)
            if j >= 0:
                delays.append(tp - ru[j][1])
    # (a') delay by anchor words (names, numbers, key nouns) said in both languages: robust to word-count drift
    adelays: list[tuple[float, float, str]] = []  # (EN time, delay, key)
    used: dict[str, float] = {}
    for w, te in en:
        lw = w.lower().strip(".,;:!?'\"’”—-")
        key = next((k for k, (e_st, _r) in ANCHORS.items() if lw.startswith(e_st)), None)
        if key is None:
            continue
        r_st = ANCHORS[key][1]
        cands = [tr for rw, tr in ru if rw.lower().strip(".,;:!?«»—-").startswith(r_st)
                 and te - 15 <= tr <= te + 6 and tr > used.get(key, -1e9)]
        if cands:
            tr = cands[0]
            used[key] = tr
            adelays.append((te, te - tr, key))
    # (b) gaps in what the speaker played (non-loud runs > 1 s), classified
    gaps = []
    i, n = 0, len(fk)
    first_loud = int(np.argmax(fk == "L")) if (fk == "L").any() else n
    last_loud = n - 1 - int(np.argmax(fk[::-1] == "L")) if (fk == "L").any() else 0
    i = first_loud
    while i <= last_loud:
        if fk[i] != "L":
            j = i
            while j <= last_loud and fk[j] != "L":
                j += 1
            seg = fk[i:j]
            played = seg[seg != "S"]
            dur = len(played) * 0.02
            if dur > 1.0:
                pos = int(fpos[i - 1]) if i else 0
                said = "".join(tg["d"] for tg in tags if tg["pos"] <= pos).rstrip()
                gaps.append({"t": round(float(ft[i]), 2), "dur": round(dur, 2),
                             "underrun_s": round(float(np.sum(played == "U")) * 0.02, 2),
                             "model_silence_s": round(float(np.sum(played == "Q")) * 0.02, 2),
                             "mid": said[-1:] not in ".!?\"”»" and bool(said), "before": said[-60:]})
            i = j
        else:
            i += 1
    mid = [g for g in gaps if g["mid"]]
    # (c) repeats: 3+-word n-grams said twice within 40 s (EN), repeated sentences
    wl = [(re.sub(r"[^\w']", "", w.lower()), t) for w, t in en]
    wl = [(w, t) for w, t in wl if w]
    reps, seen_at = [], {}
    k = 4
    for idx in range(len(wl) - k + 1):
        g = " ".join(w for w, _ in wl[idx : idx + k])
        t = wl[idx][1]
        if g in seen_at and t - seen_at[g][1] < 40 and idx - seen_at[g][0] >= k:
            reps.append({"t": round(t, 1), "ngram": g})
        seen_at[g] = (idx, t)
    # immediate doubled words / phrases ("Accursed. Accursed.")
    doubles = []
    for idx in range(1, len(wl)):
        for L in (1, 2, 3):
            if idx >= 2 * L - 1 and idx + 1 >= 2 * L:
                a = [w for w, _ in wl[idx - 2 * L + 1 : idx - L + 1]]
                b = [w for w, _ in wl[idx - L + 1 : idx + 1]]
                if a == b and a and not (L == 1 and a[0] in {"the", "a", "very", "that", "is"}):
                    doubles.append({"t": round(wl[idx][1], 1), "words": " ".join(b)})
                    break
    # stutter: loud output bursts < 0.6 s with a gap >= 0.3 s on both sides
    runs, i = [], first_loud
    while i <= last_loud:
        j = i
        while j <= last_loud and (fk[j] == "L") == (fk[i] == "L"):
            j += 1
        runs.append((fk[i] == "L", (j - i) * 0.02, float(ft[i])))
        i = j
    stutters = [round(runs[x][2], 1) for x in range(1, len(runs) - 1)
                if runs[x][0] and runs[x][1] < 0.6 and runs[x - 1][1] >= 0.3 and runs[x + 1][1] >= 0.3]
    # (d) do mid-sentence output gaps follow source pauses (shifted by the median delay)?
    src = load_audio(Path(meta["audio"]), meta["start"], meta["dur"])
    sp = source_pauses(src)
    med = statistics.median(delays) if delays else 3.0
    linked = 0
    for g in mid:
        if any(s0 + med - 3.0 <= g["t"] <= s1 + med + 2.0 for s0, s1 in sp):
            linked += 1
    # (e) phone clips
    durs = [p["dur"] for p in phrases if p["text"]]
    # output talk ratio
    span = (last_loud - first_loud + 1) * 0.02 if n else 0
    loud_s = float(np.sum(fk == "L")) * 0.02
    skipped_s = float(np.sum(fk == "S")) * 0.02

    def pct(xs: list[float], q: float) -> float:
        return round(float(np.percentile(xs, q)), 2) if xs else float("nan")

    return {
        "dir": str(d), "prompt": meta.get("prompt_file") or meta["prompt"],
        "en_words": len(en), "ru_words": len(ru), "ratio_ru_per_en": round(ratio, 2),
        "anchor_n": len(adelays), "anchor_delay_med": pct([x[1] for x in adelays], 50),
        "anchor_delay_p90": pct([x[1] for x in adelays], 90),
        "anchor_ahead_n": sum(x[1] < 0 for x in adelays), "_anchors": adelays,
        "delay_med": pct(delays, 50), "delay_p90": pct(delays, 90), "delay_max": pct(delays, 100),
        "gaps_total": len(gaps), "gaps_total_s": round(sum(g["dur"] for g in gaps), 1),
        "mid_gaps": len(mid), "mid_gaps_s": round(sum(g["dur"] for g in mid), 1),
        "mid_gaps_underrun_s": round(sum(g["underrun_s"] for g in mid), 1),
        "mid_gaps_model_silence_s": round(sum(g["model_silence_s"] for g in mid), 1),
        "mid_gaps_after_src_pause": linked, "src_pauses": len(sp),
        "repeat_4grams": len(reps), "doubles": len(doubles),
        "phrases": len(durs), "phrases_lt_1_5s": sum(x < 1.5 for x in durs),
        "phrase_med_s": pct(durs, 50), "talk_ratio": round(loud_s / span, 2) if span else 0,
        "catchup_skipped_s": round(skipped_s, 1), "stutter_bursts": len(stutters), "_stutters": stutters,
        "_gaps": gaps, "_reps": reps, "_doubles": doubles, "_en": en_text, "_src_pauses": sp,
        "_ru": " ".join(w for w, _ in ru),
    }


def analyze(dirs: list[str]) -> None:
    res = [analyze_one(Path(d)) for d in dirs]
    keys_ = [k for k in res[0] if not k.startswith("_")]
    for k in keys_:
        print(f"{k:28s}" + "".join(f"{str(r[k])[-40:]:>42s}" for r in res))
    for r in res:
        out = Path(r["dir"]) / "analysis.json"
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"\n=== {r['dir']}: mid-sentence gaps")
        for g in r["_gaps"]:
            if g["mid"]:
                print(f"  {g['t']:7.1f}s {g['dur']:4.1f}s (U {g['underrun_s']} Q {g['model_silence_s']}) …{g['before']}")
        print("  repeats:", r["_reps"][:15])
        print("  doubles:", r["_doubles"][:15])
        print("  stutters:", r["_stutters"][:20])
        print("  anchors ahead of the pastor:", [a for a in r["_anchors"] if a[1] < 0])


def simulate(dirs: list[str], buffers: list[float]) -> None:
    """Offline what-if on the recorded model stream: keep D s of voice in reserve; a pause INSIDE a sentence (spoken
    text so far does not end with . ! ?) is cut to 0.3 s while the reserve lasts; at a sentence end the voice waits
    (silence) until the reserve is back to D (max 2 s extra). Reports mid-sentence gaps > 1 s and the added delay."""
    for d in map(Path, dirs):
        fr = np.load(d / "frames.npz")
        fk, fpos = fr["kind"], fr["pos"]
        tags = [json.loads(x) for x in (d / "text_tags.jsonl").open(encoding="utf-8")]
        stream = [(k == "L", int(p)) for k, p in zip(fk, fpos, strict=True) if k != "U"]  # model frames, in order
        tpos = np.array([t["pos"] for t in tags])
        cum, cl, txt = [], [], ""
        for t in tags:
            txt += t["d"]
            cum.append(txt.rstrip()[-1:] in ".!?\"”»'")
            cl.append(txt.rstrip()[-1:] in ",;:—-")
        at = [int(np.searchsorted(tpos, p, side="right")) - 1 for _, p in stream]
        ended = [bool(cum[j]) if j >= 0 else True for j in at]
        clause = [bool(cl[j]) if j >= 0 else False for j in at]
        for D, use_commas in [(b, c) for b in buffers for c in (False, True)]:
            last_e = True
            buf: list[int] = []  # indexes of arrived, unplayed frames
            nxt, out, lat, silent_run, wait_left = 0, [], [], 0, int(D / 0.02) + 1  # pre-roll
            tick = 0
            n = len(stream)
            while nxt < n or buf:
                if nxt < n:
                    buf.append(nxt)
                    nxt += 1
                tick += 1
                while True:
                    if not buf or (len(buf) * 0.02 < D and wait_left > 0):
                        wait_left = max(0, wait_left - 1)
                        out.append(("U", last_e))
                        break
                    i = buf[0]
                    loud = stream[i][0]
                    if not loud and not ended[i] and silent_run * 0.02 >= 0.3 and len(buf) > 1:
                        buf.pop(0)  # shorten a mid-sentence pause (uses the reserve)
                        continue
                    buf.pop(0)
                    if loud:
                        silent_run = 0
                    else:
                        silent_run += 1
                        if ended[i] and silent_run == 1:
                            wait_left = 100  # at a sentence end: refill the reserve (<= 2 s)
                        elif use_commas and clause[i] and silent_run == 1:
                            wait_left = 30  # at a comma: refill a little (pause stays <= 0.9 s)
                    last_e = ended[i]
                    out.append(("L" if loud else "Q", ended[i]))
                    lat.append((tick - i) * 0.02)
                    break
            # mid-sentence gaps > 1 s in the output
            gaps, run, run_mid = [], 0, True
            first = next(j for j, o in enumerate(out) if o[0] == "L")
            for k, e in out[first:]:
                if k == "L":
                    if run * 0.02 > 1.0 and run_mid:
                        gaps.append(run * 0.02)
                    run, run_mid = 0, True
                else:
                    run += 1
                    run_mid = run_mid and not e
            clips, ln, sil, on = [], 0, 0, False  # phone clips cut like StreamOut._track (0.35 s / 6 s)
            for k, _e in out[first:]:
                loud = k == "L"
                if loud:
                    on, sil = True, 0
                elif on:
                    sil += 1
                if not on:
                    continue
                ln += 1
                if sil * 0.02 >= openai_voice.PHRASE_GAP_S or (ln * 0.02 >= openai_voice.PHRASE_MAX_S and sil * 0.02 >= 0.2) \
                        or ln * 0.02 >= openai_voice.PHRASE_MAX_S + 4:
                    clips.append((ln - sil) * 0.02)
                    ln, sil, on = 0, 0, False
            print(f"{d.name:12s} reserve {D:3.1f}s {'+commas' if use_commas else '       '}: clips {len(clips)} "
                  f"<1.5s {sum(c < 1.5 for c in clips)} med {statistics.median(clips):.1f}s | mid-sentence gaps>1s {len(gaps):3d} = {sum(gaps):5.1f}s, "
                  f"added delay median {statistics.median(lat):.2f}s p90 {np.percentile(lat, 90):.2f}s")


def speech_runs(a: np.ndarray, sr: int, min_gap_s: float = 0.15) -> list[tuple[float, float]]:
    """Speech runs in an output recording (10 ms frames, relative threshold); gaps < min_gap_s are joined."""
    fr = sr // 100
    n = len(a) // fr
    rms = np.sqrt(np.mean(a[: n * fr].reshape(n, fr).astype(np.float64) ** 2, axis=1))
    peak = float(np.percentile(rms, 95)) if n else 0.0
    loud = rms > max(peak * 0.06, 1e-4)
    runs, i = [], 0
    while i < n:
        if loud[i]:
            j = i
            while j < n and (loud[j] or (j + int(min_gap_s * 100) < n and loud[j : j + int(min_gap_s * 100)].any())):
                j += 1
            runs.append((i / 100, j / 100))
            i = j
        else:
            i += 1
    return runs


def out_metrics(path: str, channel: int | None = None) -> dict:
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a[:, channel or 0]
    runs = speech_runs(a, sr)
    lens = [e - s for s, e in runs]
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    span = (runs[-1][1] - runs[0][0]) if runs else 0
    return {"file": path, "dur_s": round(len(a) / sr, 1), "runs": len(runs),
            "runs_lt_150ms": sum(x < 0.15 for x in lens), "runs_lt_600ms": sum(x < 0.6 for x in lens),
            "run_med_s": round(statistics.median(lens), 2) if lens else 0,
            "gaps_gt_1s": sum(g > 1.0 for g in gaps), "gaps_gt_1s_total": round(sum(g for g in gaps if g > 1.0), 1),
            "talk_ratio": round(sum(lens) / span, 2) if span else 0}


def reshape(d: Path, hold: str, wav: Path | None = None, slow: float | None = None) -> dict:
    """Drive the real StreamOut (from PLAN_A_BACKEND) frame by frame with a recorded model stream (audio + text, in
    arrival order and time) and measure what the speaker would play. No OpenAI use."""
    if (d / "received.wav").exists():  # recorded since 2026-11-22 afternoon: the model's own stream + arrival times
        raw, _ = sf.read(d / "received.wav", dtype="int16")
        arr = np.load(d / "arrivals.npz")
        frames = [raw[i * FRAME : (i + 1) * FRAME] for i in range(len(raw) // FRAME)]
        pos_t = list(zip(arr["pos"], arr["t"], strict=True))
        arrive, j = [], 0
        for i in range(len(frames)):
            while j < len(pos_t) - 1 and pos_t[j][0] < (i + 1) * FRAME:
                j += 1
            arrive.append(float(pos_t[j][1]))
    else:
        fr = np.load(d / "frames.npz")
        fk, ft = fr["kind"], fr["t"]
        played, _ = sf.read(d / "played.wav", dtype="float32")
        pcm = np.clip(played * openai_voice.HEADROOM * 32768, -32768, 32767).astype(np.int16)
        idx = [i for i in range(min(len(fk), len(pcm) // FRAME)) if fk[i] != "U"]
        frames = [pcm[i * FRAME : (i + 1) * FRAME] for i in idx]
        arrive = [float(ft[i]) for i in idx]
    tags = [json.loads(x) for x in (d / "text_tags.jsonl").open(encoding="utf-8")]
    phrases: list = []
    kw = {} if slow is None else {"slow": slow}
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, phrases.append, hold=hold, **kw)
    n, fi, ti, tick, t0 = len(frames), 0, 0, 0, arrive[0]
    rec: list[tuple[str, str, int]] = []  # (L/Q/W, spoken end char, input frame index or -1)
    audio_out: list[np.ndarray] = []
    while fi < n or out.waiting_s > 0 or len(out._ofifo):  # noqa: SLF001
        t = t0 + tick * 0.02
        while fi < n and arrive[fi] <= t:
            while ti < len(tags) and tags[ti]["pos"] <= out.received:
                out.text(tags[ti]["d"])
                ti += 1
            out.write(frames[fi])
            fi += 1
        while ti < len(tags) and tags[ti]["pos"] <= out.received and (fi >= n or tags[ti]["t"] <= t):
            out.text(tags[ti]["d"])
            ti += 1
        f, loud = out._step_out()  # noqa: SLF001
        if f is None and out._ph_start is not None:  # noqa: SLF001
            out._track(np.zeros(FRAME, np.int16), False)  # noqa: SLF001
        if f is not None:
            out._track(f, loud)  # noqa: SLF001
        rec.append(("L" if loud else ("Q" if f is not None else "W"), out._spoken_end,  # noqa: SLF001
                    out.played // FRAME - 1 if f is not None else -1))
        audio_out.append(f if f is not None else np.zeros(FRAME, np.int16))
        tick += 1
        if tick > 10 * n + 1000:
            break
    out._end_phrase(final=True)  # noqa: SLF001
    while ti < len(tags):
        out.text(tags[ti]["d"])
        ti += 1
    if wav is not None:
        sf.write(wav, np.concatenate(audio_out).astype(np.float32) / 32768 / openai_voice.HEADROOM * 0.9, OUT_RATE,
                 subtype="PCM_16")
    m = timeline_metrics(rec, [a - t0 for a in arrive], [j * 0.02 for j in range(len(rec))],
                         [(p.text, p.duration_s) for p in phrases])
    return {"run": d.name, "hold": hold, "slow": getattr(out, "slow", 1.0),
            "stretched_s": round(getattr(out, "stretched_s", 0.0), 1),
            "all_input_played": out.played >= len(frames) * FRAME,
            "words_dropped": "".join(t["d"] for t in tags) != "".join(t["d"] for t in tags[:ti]), **m}


def speaker_metrics(d: Path) -> dict:
    """Metrics of what the fixed StreamOut really played in a run (steps.npz), same definitions as reshape."""
    st = np.load(d / "steps.npz")
    arr = np.load(d / "arrivals.npz")
    nfr = int(arr["pos"][-1]) // FRAME
    pos_t, arrive, j = list(zip(arr["pos"], arr["t"], strict=True)), [], 0
    for i in range(nfr):
        while j < len(pos_t) - 1 and pos_t[j][0] < (i + 1) * FRAME:
            j += 1
        arrive.append(float(pos_t[j][1]))
    rec = [(str(k), "" if e == "_" else str(e), int(i)) for k, e, i in zip(st["kind"], st["end"], st["idx"], strict=True)]
    phrases = [json.loads(x) for x in (d / "phrases.jsonl").open(encoding="utf-8")]
    return {"run": d.name, **timeline_metrics(rec, arrive, [float(x) for x in st["t"]],
                                              [(p["text"], p["dur"]) for p in phrases])}


def timeline_metrics(rec: list[tuple[str, str, int]], arrive: list[float], step_t: list[float],
                     phrases: list[tuple[str, float]]) -> dict:
    """Speaker timeline (per 20 ms: L speech / Q silence / W nothing, spoken-text end char, input frame index) ->
    runs between silences > 0.3 s, gaps (mid-sentence = text so far does not end with . ! ?), added delay."""
    runs, gaps, cur, sil, start_end = [], [], 0, 0, ""
    first = next(i for i, r in enumerate(rec) if r[0] == "L")
    last = max(i for i, r in enumerate(rec) if r[0] == "L")
    for k, e, _ in rec[first : last + 1]:
        if k == "L":
            if sil:
                if sil * 0.02 > 0.3:
                    runs.append(cur * 0.02)
                    cur = 0
                    gaps.append((sil * 0.02, start_end not in SENT_STOPS, start_end not in SENT_STOPS + ",;:—"))
                else:
                    cur += sil
            sil = 0
            cur += 1
        else:
            if sil == 0:
                start_end = e
            sil += 1
    runs.append(cur * 0.02)
    added = [step_t[j] - arrive[i] for j, (k, _, i) in enumerate(rec) if k == "L" and 0 <= i < len(arrive)]
    whole = [(t, d) for t, d in phrases if t]
    pct = lambda xs, q: round(float(np.percentile(xs, q)), 2) if xs else float("nan")  # noqa: E731
    out_loud = sum(r[0] == "L" for r in rec)
    return {"runs": len(runs), "run_med_s": pct(runs, 50), "run_p90_s": pct(runs, 90),
            "runs_lt_1s_pct": round(100 * sum(r < 1 for r in runs) / len(runs)),
            "runs_lt_0_6s": sum(r < 0.6 for r in runs), "runs_lt_0_15s": sum(r < 0.15 for r in runs),
            "mid_gaps_gt_0_6": sum(g > 0.6 and m for g, m, _ in gaps),
            "mid_gaps_gt_0_6_s": round(sum(g for g, m, _ in gaps if g > 0.6 and m), 1),
            "mid_gaps_gt_1": sum(g > 1.0 and m for g, m, _ in gaps),
            "mid_clause_gaps_gt_0_6": sum(g > 0.6 and c for g, _, c in gaps),
            "mid_clause_gaps_gt_0_6_s": round(sum(g for g, _, c in gaps if g > 0.6 and c), 1),
            "added_delay_med": pct(added, 50), "added_delay_p90": pct(added, 90), "added_delay_max": pct(added, 100),
            "phrases": len(whole), "phrases_whole_sentence_pct": round(100 * sum(
                t.rstrip().rstrip("\"'»”’)")[-1:] in SENT_STOPS for t, _ in whole) / max(1, len(whole))),
            "phrase_med_s": pct([d for _, d in whole], 50),
            "talk_ratio": round(out_loud / max(1, last - first + 1), 2)}


SENT_STOPS = ".!?…"


def _is_loud(f: np.ndarray) -> bool:
    return float(np.sqrt(np.mean(f.astype(np.float32) ** 2))) >= SILENT_OUT


GALATIANS_ANCHORS = {  # EN stem -> RU stem (Galatians 1, read aloud 2026-11-22 10:13)
    "paul": "павел", "apostle": "апостол", "dead": "мертв", "brother": "брат", "galatia": "галат", "grace": "благодат",
    "peace": "мир", "sins": "грех", "evil": "лукав", "glory": "слав", "amen": "аминь", "astonish": "удивля",
    "angel": "ангел", "heaven": "неб", "accursed": "анафем", "approval": "благовол", "please": "угожд",
    "servant": "раб", "revelation": "откровен", "judaism": "иудейств", "persecut": "гнал", "zealous": "ревнител",
    "fathers": "отеческ", "womb": "утроб", "born": "утроб", "gentiles": "язычник", "jerusalem": "иерусалим",
    "arabia": "арави", "damascus": "дамаск", "cephas": "кифа", "fifteen": "пятнадцат", "james": "иаков",
    "lie": "лгу", "syria": "сири", "cilicia": "киликий", "judea": "иуде", "faith": "вер",
}  # fmt: skip


def early(d: Path) -> dict:
    """Bible reading: how often the English (as GPT-Live sent it) came BEFORE the pastor said the word."""
    ev = [json.loads(x) for x in (d / "events.jsonl").open(encoding="utf-8")]
    def words(kind: str) -> list[tuple[str, float]]:
        out, part = [], ""
        for e in ev:
            if e.get("type") == kind:
                part += e.get("delta", "")
                *done, part = part.split(" ")
                out += [(w.lower().strip(".,;:!?«»\"'’”—-"), e["t"]) for w in done if w]
        return out
    en, ru = words("session.output_transcript.delta"), words("session.input_transcript.delta")
    leads, used = [], {}
    for w, te in en:
        key = next((k for k in GALATIANS_ANCHORS if w.startswith(k)), None)
        if key is None:
            continue
        cands = [tr for rw, tr in ru if rw.startswith(GALATIANS_ANCHORS[key]) and te - 12 <= tr <= te + 8
                 and tr > used.get(key, -1e9)]
        if cands:
            used[key] = cands[0]
            leads.append((round(te, 1), key, round(cands[0] - te, 2)))  # > 0: English came first
    ahead = [x for x in leads if x[2] > 0.3]
    text = " ".join(w for w, _ in en)
    grams = [" ".join(text.split()[i : i + 5]) for i in range(len(text.split()) - 4)]
    rep5 = len(grams) - len(set(grams))
    return {"run": d.name, "anchors": len(leads), "english_first": len(ahead),
            "english_first_pct": round(100 * len(ahead) / max(1, len(leads))),
            "lead_med_s": round(float(np.median([x[2] for x in ahead])), 2) if ahead else 0,
            "repeated_5grams": rep5, "en_words": len(text.split()), "ru_words": len(ru), "_ahead": ahead}


def native(d: Path) -> dict:
    """What the speaker played with native playback (frames.npz: one 20 ms step each, L/Q/U), as timeline_metrics,
    plus fluency extras: Russian words in the English, repeated 5-word runs, delay by anchor words."""
    fr = np.load(d / "frames.npz")
    fk, fpos = fr["kind"], fr["pos"]
    tags = [json.loads(x) for x in (d / "text_tags.jsonl").open(encoding="utf-8")]
    tpos = np.array([t["pos"] for t in tags])
    cum, txt = [], ""
    for t in tags:
        txt += t["d"]
        cum.append(txt.rstrip().rstrip("\"'»”’)")[-1:])
    rec = []
    for k, p in zip(fk, fpos, strict=True):
        j = int(np.searchsorted(tpos, p, side="right")) - 1
        rec.append(({"L": "L", "Q": "Q", "S": "S"}.get(str(k), "W"), cum[j] if j >= 0 else "", -1))
    phrases = [json.loads(x) for x in (d / "phrases.jsonl").open(encoding="utf-8")]
    m = timeline_metrics(rec, [], [i * 0.02 for i in range(len(rec))], [(p["text"], p["dur"]) for p in phrases])
    a = analyze_one(d)
    words = txt.split()
    grams = [" ".join(w.lower().strip(".,;:!?") for w in words[i : i + 5]) for i in range(len(words) - 4)]
    return {"run": d.name, "talk_ratio": m["talk_ratio"], "run_med_s": m["run_med_s"],
            "runs_lt_1s_pct": m["runs_lt_1s_pct"], "runs_lt_0_6s": m["runs_lt_0_6s"],
            "mid_gaps_gt_0_6": m["mid_gaps_gt_0_6"], "mid_gaps_gt_0_6_s": m["mid_gaps_gt_0_6_s"],
            "mid_gaps_gt_1": m["mid_gaps_gt_1"], "delay_med": a["anchor_delay_med"], "delay_p90": a["anchor_delay_p90"],
            "russian_words": len(re.findall(r"[А-Яа-яЁё]+", txt)), "repeated_5grams": len(grams) - len(set(grams)),
            "en_words": len(words), "whole_sentence_phrases_pct": m["phrases_whole_sentence_pct"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--prompt", choices=["old", "new"], default="new")
    r.add_argument("--prompt-file")
    r.add_argument("--audio", default=str(DEFAULT_AUDIO))
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--dur", type=float, default=240.0)
    r.add_argument("--tail", type=float, default=10.0)
    r.add_argument("--out", required=True)
    r.add_argument("--input-device", help="live shadow: input device name part, e.g. 'Scarlett 2i2'")
    r.add_argument("--channel", type=int, default=0)
    r.add_argument("--wide", action="store_true", help="experiment: feed the source at 24 kHz (needs ffmpeg)")
    r.add_argument("--level", action="store_true", help="experiment: bring a quiet feed to phone-mic level")
    r.add_argument("--target", default="en", help="language spoken by the voice: en (Russian -> English) or ru")
    a = sub.add_parser("analyze")
    a.add_argument("dirs", nargs="+")
    rs = sub.add_parser("reshape")
    rs.add_argument("dirs", nargs="+")
    rs.add_argument("--hold", nargs="+", default=["off", "reserve", "clause", "sentence"])
    rs.add_argument("--wav-dir")
    na = sub.add_parser("native")
    na.add_argument("dirs", nargs="+")
    ea = sub.add_parser("early")
    ea.add_argument("dirs", nargs="+")
    sm = sub.add_parser("speaker")
    sm.add_argument("dirs", nargs="+")
    o = sub.add_parser("outmetrics")
    o.add_argument("wavs", nargs="+")
    o.add_argument("--channel", type=int)
    m = sub.add_parser("simulate")
    m.add_argument("dirs", nargs="+")
    m.add_argument("--reserve", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0, 4.0])
    args = ap.parse_args()
    if args.cmd == "run":
        asyncio.run(run(args))
    elif args.cmd == "reshape":
        for dd in args.dirs:
            for h in args.hold:
                w = Path(args.wav_dir) / f"{Path(dd).name}_{h}.wav" if args.wav_dir else None
                print(json.dumps(reshape(Path(dd), h, w)))
    elif args.cmd == "native":
        for dd in args.dirs:
            print(json.dumps(native(Path(dd))))
    elif args.cmd == "early":
        for dd in args.dirs:
            r = early(Path(dd))
            print(json.dumps({k: v for k, v in r.items() if k != "_ahead"}), r["_ahead"][:12])
    elif args.cmd == "speaker":
        for dd in args.dirs:
            print(json.dumps(speaker_metrics(Path(dd))))
    elif args.cmd == "outmetrics":
        for w in args.wavs:
            print(out_metrics(w, args.channel))
    elif args.cmd == "simulate":
        simulate(args.dirs, args.reserve)
    else:
        analyze(args.dirs)


if __name__ == "__main__":
    main()
