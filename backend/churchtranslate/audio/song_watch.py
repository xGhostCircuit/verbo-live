"""Song hint, SUGGEST ONLY (owner 2026-12-06 "do all", item 9): during a live session the macOS built-in sound
classifier (Apple SoundAnalysis, offline) listens beside the recognizer; when it hears a song, Live Studio shows
"Song?". Nothing is muted, held or changed, unless the owner turned on "Mute songs by itself" (song_auto_mute,
2026-12-20; engine.py). Song starts/ends are logged so they can be compared with what was really sung.

Rules measured on the 2026-11-22 and 11-29 services (data/eval/live_2026-11-29/song_test): speech < 0.1 and
singing/choir/music > 0.3 in 4 results in a row = song (0 s of either sermon taken for a song); speech > 0.4 and
above the singing in 2 results = speech again (2026-12-20: instruments under a speaker no
longer count as a song). Other systems (Windows): no hint (code only, nothing runs).
"""

from __future__ import annotations

import contextlib
import logging
import queue
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

HERE = Path(__file__).parent / "macos"
HELPER = HERE / "sa_stream"  # built from sa_stream.swift by scripts/package/build_mac.sh (or on first use)
SONG_ON, SONG_OFF = 4, 2  # results in a row (one result per second: 3 s window, 2/3 overlap)


@dataclass
class SongState:
    song: bool = False
    _run: int = 0

    def update(self, speech: float, singing: float, choir: float, music: float) -> bool | None:
        """One classifier result. Returns True/False when the state changes, else None."""
        musical = max(singing, choir, music)
        # back to speech as soon as talking is above the SINGING: a prayer or a call over soft piano must not stay muted
        hit = (speech > 0.4 and speech > max(singing, choir)) if self.song else (speech < 0.1 and musical > 0.3)
        self._run = self._run + 1 if hit else 0
        if self._run >= (SONG_OFF if self.song else SONG_ON):
            self.song, self._run = not self.song, 0
            return self.song
        return None


def helper_path() -> Path | None:
    """The classifier helper, built from source on a Mac with the developer tools if it is missing."""
    if sys.platform != "darwin":
        return None
    if HELPER.exists():
        return HELPER
    try:
        subprocess.run(["swiftc", "-O", "-o", str(HELPER), str(HELPER.with_suffix(".swift"))], check=True,
                       capture_output=True, timeout=300)  # fmt: skip
        return HELPER
    except (OSError, subprocess.SubprocessError) as exc:
        log.info("Song hint unavailable (classifier helper not built: %s)", exc)
        return None


class SongWatch:
    """Feed 16 kHz mono float32; `on_change(song, info)` is called from a helper thread."""

    def __init__(self, on_change: Callable[[bool, dict[str, float | str]], None]) -> None:
        self.on_change = on_change
        self.state = SongState()
        self._q: queue.Queue[bytes | None] = queue.Queue(maxsize=50)  # ~5 s; a stuck helper never blocks audio
        self._p: subprocess.Popen[bytes] | None = None

    def start(self) -> bool:
        exe = helper_path()
        if exe is None:
            return False
        try:
            self._p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL)  # fmt: skip
        except OSError as exc:
            log.info("Song hint unavailable: %s", exc)
            return False
        threading.Thread(target=self._write, name="song-hint-in", daemon=True).start()
        threading.Thread(target=self._read, name="song-hint-out", daemon=True).start()
        log.info("Song hint on (suggest only: nothing is muted or held)")
        return True

    def feed(self, mono16: np.ndarray) -> None:
        if self._p is None:
            return
        with contextlib.suppress(queue.Full):  # the hint may miss a moment; the audio path never waits
            self._q.put_nowait(np.asarray(mono16, dtype=np.float32).tobytes())

    def stop(self) -> None:
        p, self._p = self._p, None
        if p is None:
            return
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(None)
        with contextlib.suppress(OSError):
            p.terminate()

    def _write(self) -> None:
        p = self._p
        while p is not None and p.stdin is not None:
            b = self._q.get()
            if b is None:
                break
            try:
                p.stdin.write(b)
                p.stdin.flush()
            except (OSError, ValueError):
                break

    def _read(self) -> None:
        p = self._p
        if p is None or p.stdout is None:
            return
        for line in p.stdout:
            v = line.decode(errors="replace").strip().split(",")
            if len(v) < 10:
                continue
            try:
                t, sp, sing, choir, music = (float(x) for x in v[:5])
            except ValueError:
                continue
            changed = self.state.update(sp, sing, choir, music)
            if changed is not None:
                info: dict[str, float | str] = {"at_s": t, "top": v[9], "singing": sing, "music": music, "speech": sp}
                log.info("Song hint: %s at %.0f s of audio (top label %s)", "SONG" if changed else "speech", t, v[9])
                self.on_change(changed, info)
        if self._p is p and self.state.song:  # the classifier stopped by itself: never leave "song" (a mute) on
            log.warning("Song hint stopped during a song; treated as speech")
            self.state = SongState()
            self.on_change(False, {"at_s": 0.0, "top": "stopped"})
