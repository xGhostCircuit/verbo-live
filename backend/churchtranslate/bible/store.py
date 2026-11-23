"""Local Russian Synodal Bible (B1, B6): built once into SQLite, read-only, offline.

Source: eBible.org "russyn" (Синодальный перевод, public domain, canon only, 66 books,
31 169 verses), bundled in data/bible/synodal/. The SHA-256 of the source file is stored
in the database; a different or modified source file rebuilds it.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from churchtranslate.bible.books import BY_EBIBLE
from churchtranslate.paths import data_dir

SOURCE = Path(__file__).resolve().parents[3] / "data" / "bible" / "synodal" / "russyn_vpl.txt"
SOURCE_SHA256 = "40b3e2c17769439b4743f94c0cf7ec18c02dbc68a6967c5bf096874fbee6a872"
EDITION = {
    "id": "rus-synodal",
    "name": "Синодальный перевод (Russian Synodal Bible)",
    "source": "eBible.org russyn (2022-11-25), canon only",
    "license": "Public domain",
    "versification": "Russian Synodal (Psalms numbered as in the Septuagint)",
}
_LINE = re.compile(r"^(\w{3}) (\d+):(\d+) (.*)$")


@dataclass(frozen=True)
class VerseText:
    book: str
    chapter: int
    verse: int
    text: str


def parse_source(path: Path = SOURCE) -> list[VerseText]:
    out: list[VerseText] = []
    for line in path.read_text("utf-8-sig").splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        book = BY_EBIBLE[m[1]].code
        out.append(VerseText(book, int(m[2]), int(m[3]), m[4].strip()))
    return out


class SynodalBible:
    """Thread-safe read access. Construct with db_path for tests; default lives in the app data dir."""

    def __init__(self, db_path: Path | None = None, source: Path = SOURCE) -> None:
        self.db_path = db_path or (data_dir() / "bible" / "rus_synodal.sqlite")
        self.source = source
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = conn.execute("SELECT value FROM meta WHERE key='source_sha256'").fetchone()
        if row is None or row[0] != digest:
            self._build(conn, digest)
        self._conn = conn
        return conn

    def _build(self, conn: sqlite3.Connection, digest: str) -> None:
        verses = parse_source(self.source)
        with conn:
            conn.execute("DROP TABLE IF EXISTS verses")
            conn.execute(
                "CREATE TABLE verses (book TEXT NOT NULL, chapter INTEGER NOT NULL, verse INTEGER NOT NULL, "
                "text TEXT NOT NULL, PRIMARY KEY (book, chapter, verse)) WITHOUT ROWID"
            )
            rows = [(v.book, v.chapter, v.verse, v.text) for v in verses]
            conn.executemany("INSERT INTO verses VALUES (?,?,?,?)", rows)
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('source_sha256', ?)", (digest,))
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('verse_count', ?)", (str(len(verses)),))

    def verse(self, book: str, chapter: int, verse: int) -> VerseText | None:
        with self._lock:
            row = (
                self._connect()
                .execute("SELECT text FROM verses WHERE book=? AND chapter=? AND verse=?", (book, chapter, verse))
                .fetchone()
            )
        return VerseText(book, chapter, verse, row[0]) if row else None

    def chapter(self, book: str, chapter: int) -> list[VerseText]:
        with self._lock:
            rows = (
                self._connect()
                .execute("SELECT verse, text FROM verses WHERE book=? AND chapter=? ORDER BY verse", (book, chapter))
                .fetchall()
            )
        return [VerseText(book, chapter, v, t) for v, t in rows]

    def all_verses(self) -> list[VerseText]:
        with self._lock:
            rows = self._connect().execute("SELECT book, chapter, verse, text FROM verses").fetchall()
        return [VerseText(*r) for r in rows]

    def chapters(self, book: str) -> int:
        with self._lock:
            row = self._connect().execute("SELECT MAX(chapter) FROM verses WHERE book=?", (book,)).fetchone()
        return int(row[0] or 0)

    def search(self, text: str, limit: int = 30) -> list[VerseText]:
        with self._lock:
            rows = (
                self._connect()
                .execute(
                    "SELECT book, chapter, verse, text FROM verses WHERE text LIKE ? LIMIT ?", (f"%{text}%", limit)
                )
                .fetchall()
            )
        return [VerseText(*r) for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._connect().execute("SELECT COUNT(*) FROM verses").fetchone()[0])
