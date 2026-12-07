"""`churchtranslate soak` (step 17): a full service run of the REAL app, with failures injected, and a report.

Starts `serve` as a separate process with its own data folder and ports (it never touches the owner's settings),
plays a recording into a live session in real time (as a microphone would), connects simulated phones to the
listener page, samples memory/CPU of the app and every child process, injects failures on a schedule, and checks
the result: nothing lost, nothing duplicated, everything in order, memory flat.

Audio: real sermon recordings (used with permission; private, not in the public project)
joined to the requested length. The phones are
SIMULATED (websocket clients that behave like the listener page); the Russian voice goes to the phones only, never to
this computer's speakers. Failures injected (each one is something that happens in a real church):

  phones_drop     every phone loses its connection at once (Wi-Fi blip) and reconnects
  translator_kill the translation process is killed (crash) mid-service
  slow_phone      one phone stops reading for 90 s (weak signal) and must catch up
  tunnel_crash    internet listening on, with a cloudflared that keeps crashing (Cloudflare outage)
  internet_down   the internet check sees no internet for 5 minutes
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FAULTS = {  # fraction of the run -> fault
    0.15: "phones_drop",
    0.30: "translator_kill",
    0.45: "slow_phone",
    0.55: "tunnel_crash",
    0.70: "tunnel_restore",
    0.80: "internet_down",
    0.86: "internet_restore",
}
SAMPLE_S = 10.0
WARMUP_S = 600.0  # memory growth is measured after models are loaded and caches are warm


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_audio(files: list[Path], minutes: float, dest: Path) -> list[dict[str, Any]]:
    """Join recordings (repeating them) to `minutes`, 16 kHz mono. Returns the spans: which file, which seconds."""
    import soundfile as sf  # noqa: PLC0415
    import soxr  # noqa: PLC0415

    want, spans, parts, at = minutes * 60.0, [], [], 0.0
    i = 0
    while at < want - 1:
        f = files[i % len(files)]
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        if sr != 16000:
            mono = soxr.resample(mono, sr, 16000)
        take = min(len(mono) / 16000, want - at)
        parts.append(mono[: int(take * 16000)])
        spans.append({"file": f.name, "from_s": round(at, 1), "to_s": round(at + take, 1)})
        at += take
        i += 1
    sf.write(str(dest), np.concatenate(parts), 16000)
    return spans


def _handles(p: Any) -> int:
    """Open files + sockets (POSIX) or handles (Windows) - a leak shows up here first."""
    return int(p.num_fds() if hasattr(p, "num_fds") else getattr(p, "num_handles", lambda: 0)())


def fake_cloudflared(folder: Path) -> Path:
    """A cloudflared that starts, prints nothing useful, and crashes after 20 s, forever (Cloudflare outage)."""
    folder.mkdir(parents=True, exist_ok=True)
    py = folder / "fake_cloudflared.py"
    py.write_text("import sys, time\nprint('ERR failed to connect to the edge', file=sys.stderr, flush=True)\n"
                  "time.sleep(20)\nsys.exit(1)\n")  # fmt: skip
    if sys.platform == "win32":
        p = folder / "cloudflared.cmd"
        p.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
    else:
        p = folder / "cloudflared"
        p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py}" "$@"\n')
        p.chmod(0o755)
    return folder


# ------------------------------------------------------------------ simulated phones


@dataclass
class Phone:
    n: int
    base: str  # ws://127.0.0.1:port
    http: str
    fetch_audio: bool = False
    seq: int = -1
    session: str | None = None
    sentences: dict[str, dict[str, Any]] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)  # sentence numbers in arrival order (first arrival only)
    speaks: int = 0
    audio_ok: int = 0
    audio_failed: int = 0
    audio_bytes: int = 0
    connects: int = 0
    snapshots: int = 0
    resets_seen: int = 0
    errors: list[str] = field(default_factory=list)
    paused_until: float = 0.0
    drop: asyncio.Event = field(default_factory=asyncio.Event)
    stop: bool = False

    async def run(self) -> None:
        import httpx  # noqa: PLC0415
        import websockets  # noqa: PLC0415

        async with httpx.AsyncClient(timeout=10) as http:
            while not self.stop:
                q = f"?after={self.seq}&session={self.session}" if self.session and self.seq >= 0 else ""
                try:
                    async with websockets.connect(self.base + "/ws" + q, max_size=None) as ws:
                        self.connects += 1
                        self.drop.clear()
                        await self._read(ws, http)
                except Exception as exc:  # noqa: BLE001 - reconnect like the page does
                    if not self.stop and len(self.errors) < 50:
                        self.errors.append(f"{time.strftime('%H:%M:%S')} {type(exc).__name__}: {exc}"[:160])
                if not self.stop:
                    await asyncio.sleep(2.0)

    async def _read(self, ws: Any, http: Any) -> None:
        while not self.stop:
            if self.drop.is_set():
                ws.transport.abort()  # no goodbye: like walking out of Wi-Fi range
                return
            if time.monotonic() < self.paused_until:
                await asyncio.sleep(0.5)  # not reading: the server's queue for this phone fills up
                continue
            try:
                raw = await asyncio.wait_for(ws.recv(), 1.0)
            except TimeoutError:
                continue
            ev = json.loads(raw)
            t, d = ev.get("type"), ev.get("data") or {}
            if "seq" in ev and isinstance(ev["seq"], int):
                self.seq = max(self.seq, ev["seq"])
            if t == "ping":
                await ws.send(json.dumps({"type": "pong", "t": ev.get("t")}))
            elif t == "snapshot":
                self.snapshots += 1
                self.session = (d.get("session") or {}).get("id", self.session)
                for s in d.get("sentences", []):
                    self._sentence(s)
            elif t == "session":
                self.session = d.get("id", self.session)
            elif t == "sentence":
                self._sentence(d)
            elif t == "speak":
                self.speaks += 1
                if self.fetch_audio:
                    try:
                        r = await http.get(self.http + d["audio"])
                        ok = r.status_code == 200 and len(r.content) > 100
                        self.audio_ok += ok
                        self.audio_failed += not ok
                        self.audio_bytes += len(r.content)
                    except Exception:  # noqa: BLE001
                        self.audio_failed += 1

    def _sentence(self, s: dict[str, Any]) -> None:
        if s.get("id") and s["id"] not in self.sentences and isinstance(s.get("n"), int):
            self.order.append(s["n"])
        if s.get("id"):
            self.sentences[s["id"]] = s


# ------------------------------------------------------------------ the run


class Soak:
    def __init__(self, out: Path, audio: Path, minutes: float, phones: int, faults: bool,
                 direction: str = "en-ru", style: str = "natural") -> None:  # fmt: skip
        self.style = style  # voice speaking style (RE9 compares natural / expressive)
        self.out, self.audio, self.minutes, self.n_phones, self.faults = out, audio, minutes, phones, faults
        self.direction = direction  # "ru-en": a Russian sermon, English voice and English phone page (RE8/RE11)
        self.data = out / "app-data"
        self.op_port, self.listen_port = free_port(), free_port()
        self.token = secrets.token_urlsafe(24)
        self.events: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.proc: subprocess.Popen[bytes] | None = None
        self.phones: list[Phone] = []
        self.t0 = 0.0

    def note(self, what: str, **info: Any) -> None:
        e = {"t_s": round(time.monotonic() - self.t0, 1), "event": what} | info
        self.events.append(e)
        print(f"[{e['t_s']:>7.0f}s] {what} {info if info else ''}", flush=True)

    def start_app(self) -> None:
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "operator.token").write_text(self.token)
        (self.data / "settings.json").write_text(json.dumps({
            "general": {"setup_completed": True},
            "audio_auto": {"enabled": False},
            "listener": {"enabled": True, "port": self.listen_port},
            "remote": {"enabled": False},
            "translation": {"enabled": True},
            "speech": {"enabled": True, "style": self.style},
            "languages": {"direction": self.direction},
        }))  # fmt: skip
        env = os.environ | {"CT_DATA_DIR": str(self.data), "CT_LISTENER_HOST": "127.0.0.1",
                            "PATH": os.pathsep.join([str(fake_cloudflared(self.out / "fake-bin")),
                                                     os.environ.get("PATH", "")])}  # fmt: skip
        log = (self.out / "server.log").open("ab")
        cmd = [sys.executable, "-m", "churchtranslate", "serve", "--no-browser", "--port", str(self.op_port)]
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

    async def api(self, method: str, path: str, timeout: float = 30, **kw: Any) -> Any:
        import httpx  # noqa: PLC0415

        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.op_port}", timeout=timeout,
                                     headers={"x-operator-token": self.token}) as c:  # fmt: skip
            r = await c.request(method, path, **kw)
            r.raise_for_status()
            return r.json()

    async def wait_ready(self) -> None:
        for _ in range(240):
            with contextlib.suppress(Exception):
                await self.api("GET", "/api/health")
                return
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError("The app exited while starting; see server.log")
            await asyncio.sleep(0.5)
        raise RuntimeError("The app did not start")

    # -------------------------------------------------------------- sampling
    def sample(self, api_ms: float | None, status: dict[str, Any]) -> None:
        import psutil  # noqa: PLC0415

        assert self.proc is not None
        main = psutil.Process(self.proc.pid)
        procs = {"app": main}
        for ch in main.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                cmd = " ".join(ch.cmdline())
                name = ("translator" if "mlx_worker" in cmd or "llama-server" in cmd
                        else "cloudflared" if "cloudflared" in cmd else "audio-watch" if "audio.watch" in cmd
                        else "model-download" if "models.fetch" in cmd else ch.name())  # fmt: skip
                procs[f"{name}:{ch.pid}"] = ch
        row: dict[str, Any] = {"t_s": round(time.monotonic() - self.t0, 1), "api_ms": api_ms}
        for k, p in procs.items():
            with contextlib.suppress(psutil.Error), p.oneshot():
                row[k] = {"rss_mb": round(p.memory_info().rss / 2**20, 1), "cpu": p.cpu_percent(),
                          "threads": p.num_threads(),
                          "fds": _handles(p)}  # fmt: skip
        row["session"] = status
        db = self.data / "churchtranslate.db"
        row["db_mb"] = round(sum(f.stat().st_size for f in self.data.glob("*.db*")) / 2**20, 2) if db.parent else None
        self.samples.append(row)

    # -------------------------------------------------------------- faults
    async def fault(self, name: str) -> None:
        import psutil  # noqa: PLC0415

        if name == "phones_drop":
            for p in self.phones:
                p.drop.set()
            self.note("fault: every phone lost its connection")
        elif name == "translator_kill":
            assert self.proc is not None
            killed = []
            for ch in psutil.Process(self.proc.pid).children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    if "mlx_worker" in " ".join(ch.cmdline()) or "llama-server" in ch.name():
                        ch.kill()
                        killed.append(ch.pid)
            self.note("fault: translation process killed", pids=killed)
        elif name == "slow_phone" and self.phones:
            self.phones[-1].paused_until = time.monotonic() + 90
            self.note("fault: one phone stopped reading for 90 s")
        elif name == "tunnel_crash":
            await self.api("PATCH", "/api/settings", json={"remote": {"enabled": True, "mode": "quick"}})
            self.note("fault: internet listening on, cloudflared keeps crashing")
        elif name == "tunnel_restore":
            await self.api("PATCH", "/api/settings", json={"remote": {"enabled": False}})
            self.note("restored: internet listening off")
        elif name == "internet_down":
            await self.api("PATCH", "/api/settings", json={"network": {"internet_check_targets": ["127.0.0.1:9"],
                                                                       "internet_check_interval_s": 5}})  # fmt: skip
            self.note("fault: internet unreachable (check target closed)")
        elif name == "internet_restore":
            await self.api("PATCH", "/api/settings", json={"network": {"internet_check_targets": ["1.1.1.1:443"],
                                                                       "internet_check_interval_s": 10}})  # fmt: skip
            self.note("restored: internet check back")

    # -------------------------------------------------------------- main loop
    async def run(self) -> dict[str, Any]:
        try:
            return await self._run()
        finally:
            self.stop_app()  # also when the run is interrupted: never leave the app (and its model) running

    def stop_app(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    async def _run(self) -> dict[str, Any]:
        self.t0 = time.monotonic()
        self.start_app()
        await self.wait_ready()
        self.note("app ready", operator_port=self.op_port, listener_port=self.listen_port)
        self.phones = [Phone(i, f"ws://127.0.0.1:{self.listen_port}", f"http://127.0.0.1:{self.listen_port}",
                             fetch_audio=i == 0) for i in range(self.n_phones)]  # fmt: skip
        tasks = [asyncio.create_task(p.run()) for p in self.phones]
        body = {"name": "Soak test", "source": "file", "file_path": str(self.audio), "realtime": True}
        t0 = time.monotonic()  # loading all models (first start on Windows: ~40 s) — the operator screen waits too
        sess = await self.api("POST", "/api/session/start", timeout=300, json=body)
        self.start_s = round(time.monotonic() - t0, 1)
        print(f"session started in {self.start_s} s", flush=True)
        sid = sess.get("session_id") or (sess.get("session") or {}).get("session_id")
        self.note("session started", session=sid)
        start = time.monotonic()
        dur = self.minutes * 60
        pending = sorted(FAULTS.items()) if self.faults else []
        next_sample = 0.0
        live = True
        while live:
            el = time.monotonic() - start
            while pending and el >= pending[0][0] * dur:
                try:
                    await self.fault(pending.pop(0)[1])
                except Exception as exc:  # noqa: BLE001 - a fault that cannot be injected is reported, run goes on
                    self.note("fault could not be injected", error=str(exc))
            if time.monotonic() >= next_sample:
                next_sample = time.monotonic() + SAMPLE_S
                t = time.perf_counter()
                try:
                    st = await self.api("GET", "/api/session")
                    api_ms = round((time.perf_counter() - t) * 1000, 1)
                except Exception as exc:  # noqa: BLE001
                    st, api_ms = {"error": str(exc)}, None
                live = st.get("session") is not None if "error" not in st else True
                self.sample(api_ms, session_numbers(st))
                if self.proc and self.proc.poll() is not None:
                    self.note("APP EXITED", code=self.proc.returncode)
                    break
            if el > dur + 1800:
                self.note("stopping: the session did not end 30 min after the audio")
                await self.api("POST", "/api/session/stop")
                break
            await asyncio.sleep(1.0)
        self.note("session ended")
        await asyncio.sleep(15)  # last sentences reach the phones
        for p in self.phones:
            p.stop = True
        for t in tasks:
            t.cancel()
        r = await self.collect(sid)
        r["direction"], r["style"] = self.direction, self.style
        if self.direction == "ru-en":  # the source is Russian: same checks, honest labels
            r["checks"] = {k.replace("English segment", "Russian segment"): v for k, v in r["checks"].items()}
            r["russian"] = r.pop("english")
        return r

    # -------------------------------------------------------------- results
    async def collect(self, sid: str | None) -> dict[str, Any]:
        segs = (await self.api("GET", f"/api/sessions/{sid}/segments")) if sid else {}
        trs = (await self.api("GET", f"/api/sessions/{sid}/translations")) if sid else {}
        speech = (await self.api("GET", f"/api/sessions/{sid}/speech")) if sid else {}
        (self.out / "segments.json").write_text(json.dumps(segs, ensure_ascii=False, indent=1))
        (self.out / "translations.json").write_text(json.dumps(trs, ensure_ascii=False, indent=1))
        (self.out / "speech.json").write_text(json.dumps(speech, ensure_ascii=False, indent=1))
        (self.out / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in self.samples))
        return analyse(segs, trs, speech, self.samples, self.phones, self.events, self.minutes)


def session_numbers(st: dict[str, Any]) -> dict[str, Any]:
    """The few numbers worth tracking over two hours (backlogs grow before anything fails)."""
    tr, sp, asr = st.get("translation") or {}, st.get("speech") or {}, st.get("asr") or {}
    stats = asr.get("stats") or {}
    return {"tr_backlog": tr.get("backlog"), "tr_done": tr.get("completed"), "tr_failed": tr.get("failed"),
            "tr_last_ms": tr.get("last_latency_ms"), "voice_queued": sp.get("queued"), "voice_lag_s": sp.get("lag_s"),
            "voice_spoken": sp.get("spoken"), "asr_received_s": asr.get("received_s"),
            "asr_pass_ms": stats.get("avg_inference_ms"), "error": st.get("error")}  # fmt: skip


def _items(doc: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(doc, list):
        return doc
    return list(doc.get(key) or doc.get("items") or [])


def slope_mb_per_h(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 10:
        return None
    t = np.array([p[0] for p in points]) / 3600
    m = np.array([p[1] for p in points])
    return round(float(np.polyfit(t, m, 1)[0]), 1)


def pct(xs: list[float], p: float) -> float | None:
    return round(float(np.percentile(xs, p)), 1) if xs else None


def analyse(segs_doc: Any, trs_doc: Any, speech_doc: Any, samples: list[dict[str, Any]], phones: list[Phone],
            events: list[dict[str, Any]], minutes: float) -> dict[str, Any]:  # fmt: skip
    segs = _items(segs_doc, "segments")
    trs = _items(trs_doc, "translations")
    sp = _items(speech_doc, "speech")
    final = [s for s in segs if s.get("status", "final") in ("final", "finalized", "committed") or "verbatim_text" in s]
    seg_ids = {s.get("segment_id") or s.get("id") for s in final}
    covered: dict[str, int] = {}
    for t in trs:
        for sid in t.get("source_segment_ids", []):
            covered[sid] = covered.get(sid, 0) + 1
    seqs = [int(s["sequence"]) for s in final if isinstance(s.get("sequence"), int)]
    gaps = []
    ordered = sorted(final, key=lambda s: s.get("start_s", 0))
    for a, b in itertools.pairwise(ordered):
        if b.get("start_s", 0) - a.get("end_s", 0) > 20:
            gaps.append({"after_s": a.get("end_s"), "gap_s": round(b["start_s"] - a["end_s"], 1)})
    texts = [(s.get("verbatim_text") or s.get("text") or "").strip().lower() for s in ordered]
    # A duplicate is the same words committed again for audio already covered (the second copy starts before the first
    # ends). A pastor reading a quote twice is the same words AFTER the first copy: real speech, not counted
    # (en-sermon-K 2537 s / 2547 s, confirmed twice in the batch reference).
    dup_text = sum(
        1
        for (a, ta), (b, tb) in itertools.pairwise(zip(ordered, texts, strict=True))
        if ta and ta == tb and len(ta.split()) > 4 and b.get("start_s", 0) < a.get("end_s", 0)
    )
    status: dict[str, int] = {}
    for t in trs:
        status[t.get("status", "?")] = status.get(t.get("status", "?"), 0) + 1
    lat = []
    for t in trs:
        lm: dict[str, Any] = t.get("latency_ms") or {}
        v = lm.get("total") or lm.get("translate")
        if v is not None:
            lat.append(float(v))
    third = max(1, len(lat) // 3)
    sp_status: dict[str, int] = {}
    for s in sp:
        sp_status[s.get("status", "?")] = sp_status.get(s.get("status", "?"), 0) + 1
    delivered = {t["thought_id"] for t in trs if t.get("status") != "pending"}

    mem: dict[str, Any] = {}
    procs = sorted({k.split(":")[0] for s in samples for k in s if isinstance(s.get(k), dict) and "rss_mb" in s[k]})
    for name in procs:
        pts = []
        for s in samples:
            rss = sum(v["rss_mb"] for k, v in s.items() if isinstance(v, dict) and "rss_mb" in v
                      and k.split(":")[0] == name)  # fmt: skip
            if rss:
                pts.append((s["t_s"], rss))
        after = [p for p in pts if p[0] >= WARMUP_S]
        mem[name] = {"start_mb": pts[0][1] if pts else None, "peak_mb": max((p[1] for p in pts), default=None),
                     "end_mb": pts[-1][1] if pts else None,
                     "growth_mb_per_h_after_warmup": slope_mb_per_h(after)}  # fmt: skip
    fds = [s["app"]["fds"] for s in samples if isinstance(s.get("app"), dict)]
    threads = [s["app"]["threads"] for s in samples if isinstance(s.get("app"), dict)]
    api_ms = [s["api_ms"] for s in samples if s.get("api_ms") is not None]
    phone_rows = []
    for p in phones:
        got = set(p.sentences)
        missing = sorted(delivered - got)
        out_of_order = sum(1 for a, b in zip(p.order, p.order[1:], strict=False) if b < a)
        phone_rows.append({"phone": p.n, "connects": p.connects, "snapshots": p.snapshots, "sentences": len(got),
                           "missing": len(missing), "out_of_order": out_of_order, "speaks": p.speaks,
                           "audio_ok": p.audio_ok, "audio_failed": p.audio_failed,
                           "audio_mb": round(p.audio_bytes / 1e6, 1), "errors": p.errors[:5]})  # fmt: skip
    uncovered = sorted(str(i) for i in seg_ids if i and i not in covered)
    twice = sorted(i for i, n in covered.items() if n > 1)
    checks = {
        "every English segment is in a translation": not uncovered,
        "no English segment translated twice": not twice,
        "no translation left pending": status.get("pending", 0) == 0,
        "English segments in order, no gaps > 20 s": seqs == sorted(seqs) and not gaps,
        "no repeated English segments": dup_text == 0,
        "phones without a forced reset got every sentence": all(
            r["missing"] == 0 for r in phone_rows if r["snapshots"] <= 1
        ),
        "phones got sentences in order": all(r["out_of_order"] == 0 for r in phone_rows),
        "phone audio downloads all worked": all(r["audio_failed"] == 0 for r in phone_rows),
        "app memory growth < 50 MB/h after warm-up": (mem.get("app", {}).get("growth_mb_per_h_after_warmup") or 0) < 50,
        "translation latency did not drift (last third p95 < 2x first third)": not lat
        or (pct(lat[-third:], 95) or 0) < 2 * max(pct(lat[:third], 95) or 1, 1000),
        "app stayed up": not any(e["event"] == "APP EXITED" for e in events),
    }
    return {
        "minutes": minutes,
        "checks": checks,
        "passed": all(checks.values()),
        "english": {"segments": len(final), "words": sum(len(t.split()) for t in texts), "gaps_over_20s": gaps,
                    "repeated": dup_text, "uncovered": uncovered[:20], "translated_twice": twice[:20]},
        "translation": {"thoughts": len(trs), "status": status, "latency_ms": {
            "p50": pct(lat, 50), "p95": pct(lat, 95), "max": pct(lat, 100),
            "first_third_p95": pct(lat[:third], 95), "last_third_p95": pct(lat[-third:], 95)}},
        "speech": sp_status,
        "voice_lag_s": voice_lag(samples, sp),
        "phones": phone_rows,
        "memory": mem,
        "app_handles": {"start": fds[0] if fds else None, "max": max(fds, default=None),
                        "end": fds[-1] if fds else None},
        "app_threads": {"start": threads[0] if threads else None, "max": max(threads, default=None),
                        "end": threads[-1] if threads else None},
        "api_ms": {"p50": pct(api_ms, 50), "p95": pct(api_ms, 95), "max": pct(api_ms, 100)},
        "events": events,
    }  # fmt: skip


def voice_lag(samples: list[dict[str, Any]], spoken: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """How far the voice was behind the pastor (s) when each sentence started (step RE8 / step 12 measure); from the
    live status samples when the spoken list has no lag (older app versions)."""
    lags = [float(x["lag_s"]) for x in spoken or [] if x.get("status") == "spoken" and x.get("lag_s") is not None]
    if not lags:
        lags = [float(s["session"]["voice_lag_s"]) for s in samples
                if isinstance(s.get("session"), dict) and s["session"].get("voice_lag_s") is not None]  # fmt: skip
    return {"samples": len(lags), "p50": pct(lags, 50), "p95": pct(lags, 95), "max": pct(lags, 100),
            "last_third_p95": pct(lags[-max(1, len(lags) // 3):], 95) if lags else None}  # fmt: skip


def write_markdown(r: dict[str, Any], spans: list[dict[str, Any]], path: Path) -> None:
    lines = [f"# Soak test — {r['minutes']:.0f} minutes", "",
             "Real sermon audio played in real time into a live session; SIMULATED phones; failures injected.", "",
             "Audio: " + ", ".join(f"{s['file']} ({s['from_s']:.0f}-{s['to_s']:.0f} s)" for s in spans), "",
             "| Check | Result |", "|---|---|"]  # fmt: skip
    lines += [f"| {k} | {'✅' if v else '❌'} |" for k, v in r["checks"].items()]
    lines += ["", "```json", json.dumps({k: r.get(k) for k in ("direction", "english", "russian", "translation",
                                                                "speech",
                                                                "voice_lag_s", "memory",
                                                          "app_handles", "app_threads", "api_ms")},
                                         ensure_ascii=False, indent=1), "```", "", "Phones:", "```json",
              json.dumps(r["phones"], ensure_ascii=False, indent=1), "```", "", "Events:"]  # fmt: skip
    lines += [f"- {e['t_s']:.0f} s: {e['event']}" for e in r["events"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(audio: list[Path], minutes: float, out: Path, phones: int, faults: bool,
         direction: str = "en-ru", style: str = "natural") -> dict[str, Any]:  # fmt: skip
    import logging  # noqa: PLC0415

    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request would bury the events
    out.mkdir(parents=True, exist_ok=True)
    wav = out / "service.wav"
    spans = build_audio(audio, minutes, wav)
    (out / "spans.json").write_text(json.dumps(spans, indent=1))
    t0 = time.time()
    import signal  # noqa: PLC0415

    def _stop(*_a: Any) -> None:
        raise KeyboardInterrupt  # turns `kill` into a normal interruption, so the app is stopped too

    signal.signal(signal.SIGTERM, _stop)
    r = asyncio.run(Soak(out, wav, minutes, phones, faults, direction, style).run())
    r["wall_minutes"] = round((time.time() - t0) / 60, 1)
    r["spans"] = spans
    (out / "report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    write_markdown(r, spans, out / "report.md")
    wav.unlink(missing_ok=True)  # 230 MB; the sermons themselves stay in data/sermons
    print(f"\n{'PASSED' if r['passed'] else 'FAILED'}: " + ", ".join(k for k, v in r["checks"].items() if not v))
    print(f"Report: {out / 'report.md'}")
    _ = statistics  # (kept for callers that extend the analysis)
    return r
