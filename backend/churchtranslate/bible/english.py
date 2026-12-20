"""English Bible text for Russian → English (P12, step RE4).

Two editions, chosen in Settings (owner decision 2026-11-13: ESV is the default):
- ESV (English Standard Version, © Crossway): imported by the church from its own copy (bible/importer.py, the
  owner's ESV PDF) into this computer's app data folder. It is never stored in git, the code or the installers.
- KJV (King James Version, 1769): bundled in data/bible/english/kjv/, public domain (the Crown patent applies only to
  printing in the UK), canon only, offline. Used when ESV is chosen but not imported on this computer, and then
  labeled KJV on screen.

Numbering: the Russian pastor quotes Synodal numbers; to_english() converts them (Synodal Psalm 22 = English 23)
with the same verified tables English → Russian uses (versification.py), inverted.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from churchtranslate.bible.books import BY_EBIBLE
from churchtranslate.bible.versification import VRS_DIR, parse_vrs, to_synodal
from churchtranslate.paths import bundled_data, data_dir

Verse = tuple[str, int, int]
KJV_SOURCE = bundled_data("bible", "english", "kjv", "eng-kjv_vpl.txt")
KJV_SHA256 = "7f46250da578d6256d195475c4c94b3909665fc7712efaf1989a58c38bf3c69e"
EDITIONS = {
    "esv": {"id": "esv", "name": "English Standard Version (ESV)", "short": "ESV",
            "license": "© Crossway. Imported by the church from its own copy; kept only on this computer.",
            "notice": "Scripture quotations are from the ESV® Bible (The Holy Bible, English Standard Version®), "
                      "© 2001 by Crossway, a publishing ministry of Good News Publishers. Used by permission. "
                      "All rights reserved."},
    "kjv": {"id": "kjv", "name": "King James Version (KJV, 1769)", "short": "KJV",
            "license": "Public domain (bundled, offline). eBible.org eng-kjv, canon only.", "notice": ""},
}  # fmt: skip
_RANGE_SQL = "SELECT verse, text FROM verses WHERE book=? AND chapter=? AND verse BETWEEN ? AND ? ORDER BY verse"
_LINE = re.compile(r"^(\w{3}) (\d+):(\d+) (.*)$")


@dataclass(frozen=True)
class EnglishVerse:
    book: str
    chapter: int
    verse: int
    text: str
    edition: str  # "esv" | "kjv"


@lru_cache(maxsize=1)
def _synodal_to_english() -> dict[Verse, list[Verse]]:
    """Inverse of to_synodal() over every English verse (eng.vrs counts)."""
    counts, _ = parse_vrs(VRS_DIR / "eng.vrs")
    out: dict[Verse, list[Verse]] = {}
    for book, chapters in counts.items():
        for ch, n in enumerate(chapters, 1):
            for v in range(1, n + 1):
                for syn in to_synodal(book, ch, v):
                    if (book, ch, v) not in out.setdefault(syn, []):
                        out[syn].append((book, ch, v))
    return out


def to_english(book: str, chapter: int, verse: int) -> list[Verse]:
    """English verse(s) for a Synodal-numbered verse. [] = no English equivalent (e.g. a psalm title, never guessed)."""
    return list(_synodal_to_english().get((book, chapter, verse), []))


def chapter_to_english(book: str, chapter: int) -> int:
    """English chapter for a Synodal chapter reference without a verse (Псалом 22 -> Psalm 23)."""
    for v in (1, 2, 3):  # verse 1 of a psalm is often only the title
        if eng := to_english(book, chapter, v):
            return eng[0][1]
    return chapter


def parse_kjv(path: Path = KJV_SOURCE) -> list[EnglishVerse]:
    out: list[EnglishVerse] = []
    for line in path.read_text("utf-8-sig").splitlines():
        m = _LINE.match(line)
        if not m or m[1] not in BY_EBIBLE:  # canon only (the file also has the Apocrypha)
            continue
        text = m[4].strip().replace("[", "").replace("]", "")  # [brackets] mark KJV italics (supplied words)
        out.append(EnglishVerse(BY_EBIBLE[m[1]].code, int(m[2]), int(m[3]), text, "kjv"))
    return out


class KjvBible:
    """Offline KJV, built once into SQLite (rebuilt if the source file changes). Thread-safe."""

    def __init__(self, db_path: Path | None = None, source: Path = KJV_SOURCE) -> None:
        self.db_path = db_path or (data_dir() / "bible" / "eng_kjv.sqlite")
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
            verses = parse_kjv(self.source)
            with conn:
                conn.execute("DROP TABLE IF EXISTS verses")
                conn.execute("CREATE TABLE verses (book TEXT, chapter INTEGER, verse INTEGER, text TEXT, "
                             "PRIMARY KEY (book, chapter, verse)) WITHOUT ROWID")  # fmt: skip
                conn.executemany("INSERT INTO verses VALUES (?,?,?,?)",
                                 [(v.book, v.chapter, v.verse, v.text) for v in verses])  # fmt: skip
                conn.execute("INSERT OR REPLACE INTO meta VALUES ('source_sha256', ?)", (digest,))
        self._conn = conn
        return conn

    def verses(self, book: str, chapter: int, first: int, last: int) -> list[EnglishVerse]:
        with self._lock:
            rows = (
                self._connect()
                .execute(
                    _RANGE_SQL,
                    (book, chapter, first, last),
                )
                .fetchall()
            )
        return [EnglishVerse(book, chapter, v, t, "kjv") for v, t in rows]

    def all_verses(self) -> list[EnglishVerse]:
        with self._lock:
            rows = self._connect().execute("SELECT book, chapter, verse, text FROM verses").fetchall()
        return [EnglishVerse(b, c, v, t, "kjv") for b, c, v, t in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._connect().execute("SELECT COUNT(*) FROM verses").fetchone()[0])


def imported_db(edition: str) -> Path:
    return data_dir() / "bible" / f"imported_{edition}.sqlite"


class ImportedBible:
    """A Bible imported with bible/importer.py (read-only)."""

    def __init__(self, edition: str, db_path: Path | None = None) -> None:
        self.edition = edition
        self.db_path = db_path or imported_db(edition)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def available(self) -> bool:
        return self.db_path.exists()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        return self._conn

    def meta(self) -> dict[str, str]:
        with self._lock:
            return dict(self._connect().execute("SELECT key, value FROM meta").fetchall())

    def verses(self, book: str, chapter: int, first: int, last: int) -> list[EnglishVerse]:
        with self._lock:
            rows = (
                self._connect()
                .execute(
                    _RANGE_SQL,
                    (book, chapter, first, last),
                )
                .fetchall()
            )
        return [EnglishVerse(book, chapter, v, t, self.edition) for v, t in rows]

    def all_verses(self) -> list[EnglishVerse]:
        with self._lock:
            rows = self._connect().execute("SELECT book, chapter, verse, text FROM verses").fetchall()
        return [EnglishVerse(b, c, v, t, self.edition) for b, c, v, t in rows]


class EnglishBible:
    """The English text used for Russian → English: the chosen edition if it is on this computer, else KJV."""

    def __init__(self, preferred: str = "esv", kjv: KjvBible | None = None, imported: ImportedBible | None = None):
        self.preferred = preferred
        self.kjv = kjv or KjvBible()
        self.imported = imported if imported is not None else (ImportedBible(preferred) if preferred != "kjv" else None)

    @property
    def active(self) -> str:
        """The edition actually used: "esv", or "kjv" (chosen, or the fallback when ESV is not imported)."""
        return self.preferred if self.imported is not None and self.imported.available() else "kjv"

    @property
    def fallback(self) -> bool:
        return self.active != self.preferred

    def verses(self, book: str, chapter: int, first: int, last: int) -> list[EnglishVerse]:
        if self.active != "kjv" and self.imported is not None:
            return self.imported.verses(book, chapter, first, last)
        return self.kjv.verses(book, chapter, first, last)

    def all_verses(self) -> list[EnglishVerse]:
        """Every verse of the edition in use."""
        if self.active != "kjv" and self.imported is not None:
            return self.imported.all_verses()
        return self.kjv.all_verses()
