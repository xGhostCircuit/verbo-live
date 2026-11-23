"""Operator API for the Bible Library (B7) and the Glossary editor (G2). Token-guarded like all operator routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from churchtranslate.bible.books import BOOKS, BY_CODE
from churchtranslate.bible.context import build_context
from churchtranslate.bible.references import find_references
from churchtranslate.bible.store import EDITION, SynodalBible
from churchtranslate.glossary.ru_en import (
    RuEnTerm,
    active_glossary_ru_en,
    glossary_block_ru_en,
    relevant_terms_ru,
    ru_en_store,
)
from churchtranslate.glossary.store import CATEGORIES, GlossaryError, GlossaryStore, Term, glossary_store
from churchtranslate.paths import data_dir

MAX_LOOKUP_VERSES = 40

router = APIRouter()
_bible: tuple[Path, SynodalBible] | None = None


def bible() -> SynodalBible:
    global _bible  # noqa: PLW0603 - one read-only Bible per data dir
    path = data_dir() / "bible" / "rus_synodal.sqlite"
    if _bible is None or _bible[0] != path:
        _bible = (path, SynodalBible(path))
    return _bible[1]


# ---------------------------------------------------------------------- Bible
@router.get("/api/bible/books")
async def books() -> Any:
    b = bible()
    return {"edition": EDITION, "books": [{"code": x.code, "en": x.en, "ru": x.ru, "ru_short": x.ru_short,
                                           "chapters": b.chapters(x.code)} for x in BOOKS]}  # fmt: skip


@router.get("/api/bible/chapter/{book}/{chapter}")
async def chapter(book: str, chapter: int) -> Any:
    if book not in BY_CODE:
        raise HTTPException(404, "Unknown book")
    verses = bible().chapter(book, chapter)
    if not verses:
        raise HTTPException(404, f"{BY_CODE[book].ru} has no chapter {chapter} in the Synodal Bible")
    return {"book": book, "ru": BY_CODE[book].ru, "chapter": chapter,
            "verses": [{"verse": v.verse, "text": v.text} for v in verses]}  # fmt: skip


@router.get("/api/bible/lookup")
async def lookup(q: str = Query(min_length=1, max_length=200)) -> Any:
    """An ENGLISH reference as the pastor would say it ("Psalm 68:1-3") -> Synodal reference + text."""
    refs = find_references(q) or find_references(q.title())
    if not refs:
        raise HTTPException(
            400, "Not a Bible reference I recognize. Try e.g. “Psalm 68:1”, “John 3:16-18”, “Romans 8”."
        )
    b = bible()
    out = []
    for c in build_context(refs, None):
        if c.ref.verse_start is None:
            verses = b.chapter(c.ref.book, c.syn_chapter)
        else:
            verses = [v for s in c.synodal[:MAX_LOOKUP_VERSES] if (v := b.verse(*s))]
        out.append({"en_ref": c.ref.label, "syn_ref": c.syn_label, "renumbered": c.renumbered,
                    "book": c.ref.book, "syn_chapter": c.syn_chapter,
                    "verses": [{"chapter": v.chapter, "verse": v.verse, "text": v.text} for v in verses]})  # fmt: skip
    return {"results": out}


@router.get("/api/bible/search")
async def search(q: str = Query(min_length=3, max_length=200)) -> Any:
    hits = bible().search(q, limit=50)
    return {"results": [{"book": v.book, "ru": BY_CODE[v.book].ru, "chapter": v.chapter, "verse": v.verse,
                         "text": v.text} for v in hits]}  # fmt: skip


# ---------------------------------------------------------------------- Glossary
class Alternative(BaseModel):
    ru: str | None = Field(default=None, max_length=300)  # English -> Russian: the Russian alternative
    en: str | None = Field(default=None, max_length=300)  # Russian -> English (RE5): the English alternative
    when: str = Field(max_length=300)


class TermIn(BaseModel):
    en: str = Field(max_length=300)
    ru: str = Field(max_length=300)
    category: str = "other"
    notes: str = Field(default="", max_length=2000)
    alternatives: list[Alternative] = Field(default_factory=list, max_length=10)

    def term(self, term_id: str | None = None, direction: str = "en-ru") -> Term:
        lang = "en" if direction == "ru-en" else "ru"
        if any(getattr(a, lang) is None for a in self.alternatives):
            raise HTTPException(422, f"Each alternative needs “{lang}” and “when”.")
        alts = [{lang: getattr(a, lang) or "", "when": a.when} for a in self.alternatives]
        cls = RuEnTerm if direction == "ru-en" else Term
        t = cls(self.en, self.ru, self.category, self.notes, alts)
        if term_id:
            t.id = term_id
        return t


class CsvIn(BaseModel):
    csv: str = Field(max_length=2_000_000)


def _refused(exc: GlossaryError) -> HTTPException:
    return HTTPException(400, str(exc))


Direction = Literal["en-ru", "ru-en"]


def _store(direction: str) -> GlossaryStore:
    """English -> Russian (default, unchanged) or the Russian -> English glossary (RE5)."""
    return ru_en_store() if direction == "ru-en" else glossary_store()


@router.get("/api/glossary")
async def glossary(q: str = "", category: str = "", direction: Direction = "en-ru") -> Any:
    version, terms = _store(direction).search(q, category)
    return {"version": version, "categories": CATEGORIES, "terms": [t.__dict__ for t in terms]}


@router.post("/api/glossary")
async def add_term(body: TermIn, direction: Direction = "en-ru") -> Any:
    try:
        version, t = _store(direction).add(body.term(direction=direction))
    except GlossaryError as exc:
        raise _refused(exc) from exc
    return {"version": version, "term": t.__dict__}


@router.put("/api/glossary/{term_id}")
async def update_term(term_id: str, body: TermIn, direction: Direction = "en-ru") -> Any:
    try:
        version, t = _store(direction).update(term_id, body.term(term_id, direction))
    except GlossaryError as exc:
        raise _refused(exc) from exc
    return {"version": version, "term": t.__dict__}


@router.delete("/api/glossary/{term_id}")
async def delete_term(term_id: str, direction: Direction = "en-ru") -> Any:
    try:
        return {"version": _store(direction).delete(term_id)}
    except GlossaryError as exc:
        raise _refused(exc) from exc


@router.get("/api/glossary/history")
async def history(direction: Direction = "en-ru") -> Any:
    return {"versions": [v.__dict__ for v in _store(direction).history()]}


@router.post("/api/glossary/restore/{version}")
async def restore(version: int, direction: Direction = "en-ru") -> Any:
    try:
        return {"version": _store(direction).restore(version)}
    except GlossaryError as exc:
        raise _refused(exc) from exc


@router.get("/api/glossary/export.csv")
async def export_csv(direction: Direction = "en-ru") -> Response:
    # BOM so Excel opens the Cyrillic correctly
    name = "glossary_ru_en.csv" if direction == "ru-en" else "glossary_en_ru.csv"
    return Response("﻿" + _store(direction).export_csv(), media_type="text/csv; charset=utf-8",
                    headers={"content-disposition": f'attachment; filename="{name}"'})  # fmt: skip


@router.post("/api/glossary/import")
async def import_csv(body: CsvIn, direction: Direction = "en-ru") -> Any:
    try:
        return _store(direction).import_csv(body.csv)
    except GlossaryError as exc:
        raise _refused(exc) from exc


@router.get("/api/glossary/test")
async def test_terms(text: str = Query(..., max_length=5000), direction: Direction = "en-ru") -> Any:
    """Terminology testing (§19): which glossary terms the translator would get for this sentence."""
    if direction == "ru-en":
        terms = relevant_terms_ru(text, active_glossary_ru_en())
        return {"terms": [t.__dict__ for t in terms], "prompt": glossary_block_ru_en(terms)}
    from churchtranslate.translation.prompt import active_glossary, glossary_block, relevant_terms  # noqa: PLC0415

    found = relevant_terms(text, active_glossary())
    return {"terms": [{"en": g.en, "ru": g.ru, "notes": g.notes, "alternatives": g.alternatives} for g in found],
            "prompt": glossary_block(found)}  # fmt: skip


# ---------------------------------------------------------------------- English Bible (Russian → English, RE4)
MAX_BIBLE_UPLOAD = 60 * 1024 * 1024


def english_bible_status() -> dict[str, Any]:
    from churchtranslate.bible.english import EDITIONS, ImportedBible  # noqa: PLC0415

    esv = ImportedBible("esv")
    meta = esv.meta() if esv.available() else {}
    return {
        "editions": {k: {"name": v["name"], "short": v["short"], "license": v["license"]} for k, v in EDITIONS.items()},
        "esv_imported": esv.available(),
        "esv_verses": int(meta.get("verse_count", 0) or 0),
        "esv_source_file": meta.get("source_file", ""),
        "esv_notice": EDITIONS["esv"]["notice"],
    }


@router.get("/api/bible/english")
def get_english_bible() -> dict[str, Any]:
    return english_bible_status()


@router.post("/api/bible/english/import")
async def import_english_bible(request: Request, filename: str = Query(..., max_length=200)) -> dict[str, Any]:
    """Body: the file itself (the church's own ESV PDF). Read on this computer, stored in its app data only."""
    import asyncio  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    from churchtranslate.bible.importer import import_bible  # noqa: PLC0415

    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise HTTPException(400, "Choose the Bible as a PDF file (or an eBible.org _vpl.txt file).")
    body = await request.body()
    if not body or len(body) > MAX_BIBLE_UPLOAD:
        raise HTTPException(400, "The file is empty or larger than 60 MB.")
    folder = data_dir() / "bible"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=suffix, delete=False) as f:
        f.write(body)
        tmp = Path(f.name)
    try:
        src = tmp.with_name(Path(filename).name)
        tmp.replace(src)
        rep = await asyncio.to_thread(import_bible, src, "esv", "imported by the operator from the church's own copy")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)
        (folder / Path(filename).name).unlink(missing_ok=True)
    return {**english_bible_status(), "imported_books": rep.books, "imported_verses": rep.verses,
            "left_out": rep.chapters_short}  # fmt: skip


@router.delete("/api/bible/english/esv")
def remove_english_bible() -> dict[str, Any]:
    from churchtranslate.bible.english import imported_db  # noqa: PLC0415

    imported_db("esv").unlink(missing_ok=True)
    return english_bible_status()
