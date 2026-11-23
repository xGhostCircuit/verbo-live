"""SQLite session history. Finalized source segments are append-only:
there is no UPDATE path for segment text; corrections go in `revisions`."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from churchtranslate.contracts import (
    FinalTranscriptSegment,
    PipelineError,
    Revision,
    SpeechSegment,
    ThoughtTranslation,
    now_ms,
)
from churchtranslate.paths import data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL,
  asr_provider TEXT, asr_model TEXT, started_ms INTEGER NOT NULL, ended_ms INTEGER, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
  segment_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id),
  sequence INTEGER NOT NULL, start_s REAL, end_s REAL, verbatim_text TEXT NOT NULL,
  paragraph_start INTEGER, body TEXT NOT NULL, UNIQUE(session_id, sequence)
);
CREATE TRIGGER IF NOT EXISTS segments_append_only BEFORE UPDATE OF verbatim_text ON segments
BEGIN SELECT RAISE(ABORT, 'finalized source text is append-only; add a revision instead'); END;
CREATE TABLE IF NOT EXISTS revisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, segment_id TEXT NOT NULL REFERENCES segments(segment_id), body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translations (
  thought_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id),
  sequence INTEGER NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL, UNIQUE(session_id, sequence)
);
CREATE TABLE IF NOT EXISTS speech (
  thought_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id),
  sequence INTEGER NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS errors (
  error_id TEXT PRIMARY KEY, session_id TEXT, segment_id TEXT, stage TEXT, message TEXT, at_ms INTEGER
);
"""


class SessionStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_dir() / "sessions.db"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        # Sessions left "live" by a crash are marked so history is honest.
        self._db.execute("UPDATE sessions SET status='interrupted' WHERE status='live'")

    def create_session(self, session_id: str, name: str, source: str, provider: str, model: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,NULL,'live')",
                (session_id, name, source, provider, model, now_ms()),
            )

    def end_session(self, session_id: str, status: str = "ended") -> None:
        with self._lock:
            self._db.execute(
                "UPDATE sessions SET ended_ms=?, status=? WHERE session_id=?", (now_ms(), status, session_id)
            )

    def add_segment(self, seg: FinalTranscriptSegment) -> None:
        """Raises sqlite3.IntegrityError on a duplicate sequence (duplicate protection)."""
        with self._lock:
            self._db.execute(
                "INSERT INTO segments VALUES (?,?,?,?,?,?,?,?)",
                (seg.segment_id, seg.session_id, seg.sequence, seg.start_s, seg.end_s, seg.verbatim_text,
                 int(seg.paragraph_start), seg.model_dump_json()),
            )  # fmt: skip

    def add_revision(self, segment_id: str, rev: Revision) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO revisions (segment_id, body) VALUES (?,?)", (segment_id, rev.model_dump_json())
            )

    def segment(self, session_id: str, segment_id: str) -> FinalTranscriptSegment | None:
        return next((s for s in self.segments(session_id) if s.segment_id == segment_id), None)

    def upsert_translation(self, t: ThoughtTranslation) -> None:
        """Translations move PENDING -> TRANSLATED/FAILED; the English source table is never touched."""
        with self._lock:
            self._db.execute(
                "INSERT INTO translations VALUES (?,?,?,?,?) ON CONFLICT(thought_id) DO UPDATE SET "
                "status=excluded.status, body=excluded.body",
                (t.thought_id, t.session_id, t.sequence, t.status.value, t.model_dump_json()),
            )

    def translation(self, session_id: str, thought_id: str) -> ThoughtTranslation | None:
        with self._lock:
            row = self._db.execute(
                "SELECT body FROM translations WHERE session_id=? AND thought_id=?", (session_id, thought_id)
            ).fetchone()
        return ThoughtTranslation.model_validate_json(row[0]) if row else None

    def translations(self, session_id: str) -> list[ThoughtTranslation]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM translations WHERE session_id=? ORDER BY sequence", (session_id,)
            ).fetchall()
        return [ThoughtTranslation.model_validate_json(b) for (b,) in rows]

    def upsert_speech(self, seg: SpeechSegment) -> None:
        """What the Russian voice actually said, and when (subtitle timeline, history)."""
        with self._lock:
            self._db.execute(
                "INSERT INTO speech VALUES (?,?,?,?,?) ON CONFLICT(thought_id) DO UPDATE SET "
                "status=excluded.status, body=excluded.body",
                (seg.thought_id, seg.session_id, seg.sequence, seg.status.value, seg.model_dump_json()),
            )

    def speech(self, session_id: str) -> list[SpeechSegment]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM speech WHERE session_id=? ORDER BY sequence", (session_id,)
            ).fetchall()
        return [SpeechSegment.model_validate_json(b) for (b,) in rows]

    def add_error(self, err: PipelineError) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO errors VALUES (?,?,?,?,?,?)",
                (err.error_id, err.session_id, err.segment_id, err.stage, err.message, err.at_ms),
            )

    def list_sessions(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM segments g WHERE g.session_id=s.session_id) AS segments "
                "FROM sessions s ORDER BY started_ms DESC LIMIT ?",
                (limit,),
            )
            cols = [c[0] for c in rows.description]
            return [dict(zip(cols, r, strict=True)) for r in rows.fetchall()]

    def segments(self, session_id: str) -> list[FinalTranscriptSegment]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM segments WHERE session_id=? ORDER BY sequence", (session_id,)
            ).fetchall()
            revs = self._db.execute(
                "SELECT r.segment_id, r.body FROM revisions r JOIN segments s USING(segment_id) "
                "WHERE s.session_id=? ORDER BY r.id",
                (session_id,),
            ).fetchall()
        segs = [FinalTranscriptSegment.model_validate_json(b) for (b,) in rows]
        by_id = {s.segment_id: s for s in segs}
        for sid, body in revs:
            by_id[sid].revisions.append(Revision.model_validate(json.loads(body)))
        return segs

    def close(self) -> None:
        self._db.close()
