"""Versioned church glossary, English -> Russian (G1, G2, G3).

The church edits terms in the Glossary screen. Every change (add, edit, delete,
CSV import, restore) creates a new version holding a full snapshot, so any
version can be restored and the history doubles as the audit log. The first use
seeds version 1 from the bundled starter glossary (data/glossary/en_ru_starter.json).

The translator and the meaning reviewer read the current version (prompt.py).
"""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from churchtranslate.contracts import now_ms
from churchtranslate.paths import data_dir

STARTER = Path(__file__).resolve().parents[3] / "data" / "glossary" / "en_ru_starter.json"
CATEGORIES = ["theology", "bible_book", "names", "place", "church", "liturgy", "social", "idiom", "phrase", "other"]
CSV_FIELDS = ["en", "ru", "category", "notes", "alternatives"]
MAX_LEN = 300


class GlossaryError(ValueError):
    """A change was refused (shown to the operator as is)."""


@dataclass
class Term:
    en: str
    ru: str
    category: str = "other"
    notes: str = ""
    alternatives: list[dict[str, str]] = field(default_factory=list)  # [{"ru": ..., "when": ...}]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def clean(self) -> Term:
        en, ru = " ".join(self.en.split()), " ".join(self.ru.split())
        if not en or not ru:
            raise GlossaryError("Both the English term and the Russian translation are required.")
        if len(en) > MAX_LEN or len(ru) > MAX_LEN or len(self.notes) > 2000:
            raise GlossaryError("A term or its note is too long.")
        if not re.search(r"[A-Za-z]", en):
            raise GlossaryError("The English term must contain English letters.")
        alts = []
        for a in self.alternatives:
            a_ru, when = " ".join(str(a.get("ru", "")).split()), " ".join(str(a.get("when", "")).split())
            if a_ru:
                if not when:
                    raise GlossaryError(f"Say when to use the alternative «{a_ru}».")
                alts.append({"ru": a_ru, "when": when})
        cat = self.category if self.category in CATEGORIES else "other"
        return Term(en, ru, cat, self.notes.strip(), alts, self.id)


@dataclass
class Version:
    version: int
    created_ms: int
    action: str  # seed | add | edit | delete | import | restore
    summary: str
    terms: int


def _alts_to_text(alts: list[dict[str, str]], lang: str = "ru") -> str:
    return "; ".join(f"{a[lang]} ({a['when']})" for a in alts)


def _alts_from_text(text: str, lang: str = "ru") -> list[dict[str, str]]:
    out = []
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        m = re.fullmatch(r"(.+?)\s*\((.+)\)", part)
        if not m:
            example = "милость (general kindness)" if lang == "ru" else "favor (kindness between people)"
            raise GlossaryError(f"Alternative «{part}» must look like: {example}")
        out.append({lang: m[1].strip(), "when": m[2].strip()})
    return out


class GlossaryStore:
    """English -> Russian. Subclasses (glossary/ru_en.py) change the hooks below; these defaults are the original
    English -> Russian behavior."""

    term_cls: type[Term]  # set after Term subclasses exist (below)
    alt_lang = "ru"  # language of the alternatives
    csv_fields = CSV_FIELDS
    db_name = "glossary.sqlite"

    def _key(self, t: Term) -> str:
        return t.en.lower()

    def _label(self, t: Term) -> str:
        return f"“{t.en}” = {t.ru}"

    def _dup_message(self, t: Term, clash: Term) -> str:
        return f"“{t.en}” is already in the glossary (= {clash.ru}). Edit that term instead."

    def __init__(self, db_path: Path | None = None, starter: Path = STARTER) -> None:
        self.db_path = db_path or (data_dir() / self.db_name)
        self.starter = starter
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------ storage
    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS versions (version INTEGER PRIMARY KEY, created_ms INTEGER NOT NULL, "
                "action TEXT NOT NULL, summary TEXT NOT NULL, snapshot TEXT NOT NULL)"
            )
            self._conn = conn
            if conn.execute("SELECT COUNT(*) FROM versions").fetchone()[0] == 0:
                data = json.loads(self.starter.read_text("utf-8"))
                terms = [self.term_cls(e["en"], e["ru"], e.get("category") or "other", e.get("notes") or "",
                                       list(e.get("alternatives") or [])).clean() for e in data["entries"]]  # fmt: skip
                self._commit(terms, "seed", f"Starter glossary ({len(terms)} terms)")
        return self._conn

    def _commit(self, terms: list[Term], action: str, summary: str) -> int:
        assert self._conn is not None
        snap = json.dumps([asdict(t) for t in sorted(terms, key=self._key)], ensure_ascii=False)
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO versions (created_ms, action, summary, snapshot) VALUES (?,?,?,?)",
                (now_ms(), action, summary, snap),
            )
        return int(cur.lastrowid or 0)

    def _snapshot(self, version: int | None = None) -> tuple[int, list[Term]]:
        q = "SELECT version, snapshot FROM versions " + (
            "WHERE version=?" if version is not None else "ORDER BY version DESC LIMIT 1"
        )
        row = self._db().execute(q, (version,) if version is not None else ()).fetchone()
        if row is None:
            raise GlossaryError(f"Version {version} does not exist.")
        return int(row[0]), [self.term_cls(**t) for t in json.loads(row[1])]

    # ------------------------------------------------------------------ reads
    def current(self) -> tuple[int, list[Term]]:
        with self._lock:
            return self._snapshot()

    def version(self) -> int:
        with self._lock:
            return int(self._db().execute("SELECT MAX(version) FROM versions").fetchone()[0])

    def search(self, query: str = "", category: str = "") -> tuple[int, list[Term]]:
        v, terms = self.current()
        q = query.strip().lower()
        out = [t for t in terms if (not category or t.category == category)
               and (not q or q in t.en.lower() or q in t.ru.lower() or q in t.notes.lower())]  # fmt: skip
        return v, out

    def history(self, limit: int = 200) -> list[Version]:
        with self._lock:
            rows = (
                self._db()
                .execute(
                    "SELECT version, created_ms, action, summary, snapshot FROM versions ORDER BY version DESC LIMIT ?",
                    (limit,),
                )
                .fetchall()
            )
        return [Version(r[0], r[1], r[2], r[3], len(json.loads(r[4]))) for r in rows]

    # ------------------------------------------------------------------ writes
    def _check_unique(self, terms: list[Term], t: Term) -> None:
        clash = next((x for x in terms if x.id != t.id and self._key(x) == self._key(t)), None)
        if clash:
            raise GlossaryError(self._dup_message(t, clash))

    def add(self, term: Term) -> tuple[int, Term]:
        t = term.clean()
        with self._lock:
            _, terms = self._snapshot()
            self._check_unique(terms, t)
            return self._commit([*terms, t], "add", f"Added {self._label(t)}"), t

    def update(self, term_id: str, term: Term) -> tuple[int, Term]:
        with self._lock:
            _, terms = self._snapshot()
            old = next((x for x in terms if x.id == term_id), None)
            if old is None:
                raise GlossaryError("That term no longer exists (it may have been deleted).")
            t = self.term_cls(term.en, term.ru, term.category, term.notes, term.alternatives, term_id).clean()
            self._check_unique(terms, t)
            if asdict(t) == asdict(old):
                return self._snapshot()[0], t
            changed = self._label(old) + (f" → {self._label(t)}" if (old.en, old.ru) != (t.en, t.ru) else "")
            return self._commit([t if x.id == term_id else x for x in terms], "edit", f"Edited {changed}"), t

    def delete(self, term_id: str) -> int:
        with self._lock:
            _, terms = self._snapshot()
            old = next((x for x in terms if x.id == term_id), None)
            if old is None:
                raise GlossaryError("That term no longer exists.")
            return self._commit([x for x in terms if x.id != term_id], "delete", f"Deleted {self._label(old)}")

    def restore(self, version: int) -> int:
        with self._lock:
            _, terms = self._snapshot(version)
            return self._commit(terms, "restore", f"Restored version {version} ({len(terms)} terms)")

    # ------------------------------------------------------------------ CSV
    def export_csv(self) -> str:
        _, terms = self.current()
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=self.csv_fields, lineterminator="\n")
        w.writeheader()
        for t in terms:
            w.writerow({"en": t.en, "ru": t.ru, "category": t.category, "notes": t.notes,
                        "alternatives": _alts_to_text(t.alternatives, self.alt_lang)})  # fmt: skip
        return buf.getvalue()

    def import_csv(self, text: str) -> dict:
        """Merge: rows with a known English term update it, new ones are added. Nothing is deleted.
        All-or-nothing: any invalid row refuses the whole import (with every row error listed)."""
        reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
        if not reader.fieldnames or not {"en", "ru"} <= {f.strip().lower() for f in reader.fieldnames}:
            raise GlossaryError("The CSV needs a header row with at least the columns: en, ru")
        present = {f.strip().lower() for f in reader.fieldnames}
        rows: list[Term] = []
        errors: list[str] = []
        for n, raw in enumerate(reader, start=2):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
            if not any(r.values()):
                continue
            try:
                alts = _alts_from_text(r.get("alternatives", ""), self.alt_lang)
                rows.append(self.term_cls(r.get("en", ""), r.get("ru", ""), r.get("category") or "other",
                                          r.get("notes", ""), alts).clean())  # fmt: skip
            except GlossaryError as exc:
                errors.append(f"Row {n}: {exc}")
        if errors:
            raise GlossaryError("Nothing was imported. " + " ".join(errors[:10]))
        with self._lock:
            _, terms = self._snapshot()
            by_en = {self._key(t): t for t in terms}
            added = updated = unchanged = 0
            for t in rows:
                old = by_en.get(self._key(t))
                if old is None:
                    by_en[self._key(t)] = t
                    added += 1
                    continue
                # A column the CSV does not have keeps the existing value (an en,ru file must not wipe notes).
                merged = self.term_cls(t.en, t.ru, t.category if "category" in present else old.category,
                                       t.notes if "notes" in present else old.notes,
                                       t.alternatives if "alternatives" in present else old.alternatives,
                                       old.id)  # fmt: skip
                if asdict(merged) != asdict(old):
                    by_en[self._key(t)] = merged
                    updated += 1
                else:
                    unchanged += 1
            version = self._snapshot()[0]
            if added or updated:
                summary = f"CSV import: {added} added, {updated} updated, {unchanged} unchanged"
                version = self._commit(list(by_en.values()), "import", summary)
        return {"version": version, "added": added, "updated": updated, "unchanged": unchanged}


GlossaryStore.term_cls = Term

_store: GlossaryStore | None = None
_store_path: Path | None = None


def glossary_store() -> GlossaryStore:
    """The app's glossary (per data directory; tests get their own)."""
    global _store, _store_path
    path = data_dir() / "glossary.sqlite"
    if _store is None or _store_path != path:
        _store, _store_path = GlossaryStore(path), path
    return _store
