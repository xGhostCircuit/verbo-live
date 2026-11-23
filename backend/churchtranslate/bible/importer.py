"""Import a Bible the church supplies (P12 step RE4): the owner's ESV PDF, or any eBible.org VPL text file.

The imported text is stored only in this computer's app data folder (never in git, the code or the installers):
each church imports a Bible it has the right to use. The source file's SHA-256 and the person's statement of
permission are recorded with it.

PDF layout supported (verified on "The Holy Bible, English Standard Version", calibre 0.7.57, 5 973 pages):
book name in capitals on its own line (form feed before it), then "Chapter N" links, then the text; each chapter
starts "C:1 …", later verse numbers are glued to the first word ("2The earth …"), footnote markers "[12]", section
headings on their own line, and a "Footnotes" section ends each book. One-chapter books start "1 …".
Text comes from `pdftotext` (poppler), which must be installed to import a PDF.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from churchtranslate.bible.books import BOOKS
from churchtranslate.bible.english import EnglishVerse, imported_db
from churchtranslate.bible.versification import VRS_DIR, parse_vrs

_FOOTNOTE = re.compile(r"\[\d+\]")


@dataclass
class ImportReport:
    verses: int = 0
    books: int = 0
    missing_books: list[str] = field(default_factory=list)
    chapters_short: list[str] = field(default_factory=list)  # fewer verses than English numbering (ESV omissions)
    chapters_long: list[str] = field(default_factory=list)
    skipped_verse_numbers: list[str] = field(default_factory=list)


def pdf_text(pdf: Path) -> str:
    exe = shutil.which("pdftotext")
    if not exe:
        raise RuntimeError("pdftotext (poppler) is needed to import a PDF: brew install poppler")
    return subprocess.run([exe, str(pdf), "-"], capture_output=True, text=True, check=True).stdout


def _book_segments(lines: list[str]) -> list[tuple[str, list[str]]]:
    """[(book code, text lines)] in canon order, footnote sections removed."""
    names = [b.en.upper() for b in BOOKS]
    first = next(i for i, ln in enumerate(lines) if ln.startswith("1:1 In the beginning"))
    start = max(i for i in range(first) if lines[i] == names[0])
    found: list[tuple[str, int]] = [(BOOKS[0].code, start)]
    pos = start
    for book, name in zip(BOOKS[1:], names[1:], strict=True):
        try:
            pos = next(i for i in range(pos + 1, len(lines)) if lines[i] == name)
        except StopIteration:
            continue
        found.append((book.code, pos))
    out = []
    for k, (code, s) in enumerate(found):
        e = found[k + 1][1] if k + 1 < len(found) else len(lines)
        seg = lines[s + 1 : e]
        if "Footnotes" in seg:
            seg = seg[: seg.index("Footnotes")]
        out.append((code, seg))
    return out


_SMALL = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "over",
    "the",
    "to",
    "with",
    "is",
    "are",
    "be",
    "his",
    "her",
    "my",
    "your",
    "our",
    "their",
    "against",
    "about",
    "before",
    "after",
    "among",
    "upon",
    "under",
    "through",
    "who",
    "not",
    "up",
    "down",
    "out",
    "off",
    "that",
}
_SUPERSCRIPTION = re.compile(
    r"^(A |To the choirmaster|Of David|Of Solomon|A Psalm|A Song|A Maskil|A Miktam|A Prayer|According to|With stringed)"
)


def _title_like(ln: str, allow_commas: bool = False) -> bool:
    """A section heading: no end punctuation and every significant word capitalized ("Abraham Intercedes for Sodom")."""
    if not ln or re.match(r"[\d“‘\"'(]", ln) or re.search(r"[.;:,”’\"')\]—-]$", ln) or len(ln) > 80:
        return False
    if ("," in ln and not allow_commas) or re.search(r"\d", ln) or (ln[-1] in "?!" and len(ln.split()) < 3):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z']*", ln)
    return bool(words) and all(w[0].isupper() or w.lower() in _SMALL for w in words)


def _title_upto_verse(lines: list[str], i: int) -> bool:
    """A psalm title may wrap over several lines; it ends right before "N:1 …"."""
    for ln in lines[i : i + 10]:
        if re.match(r"\d+:1 ", ln):
            return True
        if re.match(r"\d", ln):
            return False
    return False


def _strip_psalm_titles(lines: list[str]) -> list[str]:
    """Before each "N:1 …" in Psalms: drop the title ("To the choirmaster. A Psalm of David …", may wrap) and the
    section heading above it (may contain commas: "Your Throne, O God, Is Forever")."""
    drop: set[int] = set()
    for i, ln in enumerate(lines):
        if not re.match(r"\d+:1 ", ln):
            continue
        j = i
        sup = next((k for k in range(i - 1, max(i - 11, -1), -1) if _SUPERSCRIPTION.match(lines[k])), None)
        if sup is not None and not any(re.match(r"\d", lines[k]) for k in range(sup, i)):
            j = sup
        while j - 1 >= 0 and _title_like(lines[j - 1].replace(",", ""), allow_commas=True):
            j -= 1
        drop.update(range(j, i))
    return [ln for k, ln in enumerate(lines) if k not in drop]


def _clean_paragraphs(seg: list[str], book: str) -> list[str]:
    """Drop chapter-link lines, section headings (may wrap to two lines) and psalm titles; keep verse text."""
    lines = [ln for ln in seg if ln and not re.fullmatch(r"Chapter \d+", ln)]
    if book == "PSA":
        lines = _strip_psalm_titles(lines)
    keep: list[str] = []
    prev_heading = False
    for i, ln in enumerate(lines):
        prev_text = keep[-1] if keep else ""
        after_sentence = not keep or re.search(r"[.!?;:”’\"')\]]$|\[\d+\]$|\bSelah$", prev_text) is not None
        if _title_like(ln) and (after_sentence or prev_heading):
            prev_heading = True
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if (
            book == "PSA"
            and not re.match(r"\d", ln)
            and (prev_heading or _SUPERSCRIPTION.match(ln))
            and (re.match(r"\d+:1 ", nxt) or (prev_heading and _title_upto_verse(lines, i)))
        ):
            prev_heading = True  # psalm title, not a verse in English numbering
            continue
        prev_heading = False
        keep.append(ln)
    return keep


def parse_esv_pdf_text(text: str) -> tuple[list[EnglishVerse], ImportReport]:
    lines = [ln.replace("\f", "").strip() for ln in text.splitlines()]
    counts, _ = parse_vrs(VRS_DIR / "eng.vrs")
    rep = ImportReport()
    verses: list[EnglishVerse] = []
    segs = _book_segments(lines)
    rep.missing_books = [b.code for b in BOOKS if b.code not in {c for c, _ in segs}]
    for code, seg in segs:
        body = _FOOTNOTE.sub("", " ".join(_clean_paragraphs(seg, code)))
        body = re.sub(r"\s+", " ", body)
        expected = counts.get(code, [])
        chapters = (
            re.split(r"(?:(?<=\s)|^)(\d+):1 ", body) if len(expected) > 1 else ["", "1", re.sub(r"^1 ", "", body)]
        )
        rep.books += 1
        for k in range(1, len(chapters) - 1, 2):
            ch, ctext = int(chapters[k]), chapters[k + 1]
            want = expected[ch - 1] if ch - 1 < len(expected) else 0
            got = _split_verses(code, ch, ctext, want, rep)
            verses += got
            if len(got) < want:
                rep.chapters_short.append(f"{code} {ch}: {len(got)}/{want}")
            elif len(got) > want:
                rep.chapters_long.append(f"{code} {ch}: {len(got)}/{want}")
    rep.verses = len(verses)
    return verses, rep


def _verse_patterns(m: int, exact: bool) -> list[re.Pattern[str]]:
    """How a verse number appears: glued to the next word ("2The earth"); for the expected number only, also after a
    sentence end with a space ("forever. 17 And") or glued to a count ("512,000" = verse 5, "12,000")."""
    out = [re.compile(rf"(?:(?<=\s)|(?<=[—\"“”’'(]))({m})(?=[A-Za-z“‘\"'(—\[])")]
    if exact:
        out.append(re.compile(rf"(?<=[.,;:!?”’\")\]—] )({m}) (?=[A-Z“‘])"))
        out.append(re.compile(rf"(?<=\s)({m})(?=[1-9]\d{{0,2}},\d{{3}}\b)"))
        out.append(re.compile(rf"(?<=— )({m}) (?=[a-z])"))
        if m >= 10:  # "1030 bowls" = verse 10, "30 bowls" (ESV writes 1,000 and up with a comma)
            out.append(re.compile(rf"(?<=\s)({m})(?=[1-9]\d\b)"))
    return out


def _split_verses(code: str, ch: int, text: str, want: int, rep: ImportReport) -> list[EnglishVerse]:
    """Verse 1 is the start; each next number n is glued to the following word. ESV leaves some verses out (e.g.
    Matthew 17:21, kept only in a footnote), so a missing number may be skipped (recorded)."""
    starts = [(1, 0)]
    pos, n = 0, 2
    while n <= max(want, 1) + 3:
        hit = None
        for m in (n, n + 1, n + 2):  # allow up to two omitted verse numbers
            for r in _verse_patterns(m, exact=m == n):
                if (mm := r.search(text, pos)) and (hit is None or mm.start() < hit[1].start()):
                    hit = (m, mm)
        if hit is None:
            break
        m, mm = hit
        if m != n:
            rep.skipped_verse_numbers += [f"{code} {ch}:{x}" for x in range(n, m)]
        starts.append((m, mm.start()))
        pos, n = mm.end(), m + 1
    out = []
    for k, (v, s) in enumerate(starts):
        e = starts[k + 1][1] if k + 1 < len(starts) else len(text)
        t = text[s:e].strip()
        t = re.sub(rf"^{v}(?=\D|\d{{1,3}},\d{{3}})", "", t).strip() if k else t
        if t:
            out.append(EnglishVerse(code, ch, v, t, "esv"))
    return out


def parse_vpl(path: Path, edition: str) -> list[EnglishVerse]:
    from churchtranslate.bible.books import BY_EBIBLE  # noqa: PLC0415

    out = []
    for line in path.read_text("utf-8-sig").splitlines():
        if (m := re.match(r"^(\w{3}) (\d+):(\d+) (.*)$", line)) and m[1] in BY_EBIBLE:
            out.append(EnglishVerse(BY_EBIBLE[m[1]].code, int(m[2]), int(m[3]), m[4].strip(), edition))
    return out


def save_imported(verses: list[EnglishVerse], edition: str, source: Path, permission: str) -> Path:
    db = imported_db(edition)
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    with conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("CREATE TABLE verses (book TEXT, chapter INTEGER, verse INTEGER, text TEXT, "
                     "PRIMARY KEY (book, chapter, verse)) WITHOUT ROWID")  # fmt: skip
        conn.executemany("INSERT OR REPLACE INTO verses VALUES (?,?,?,?)",
                         [(v.book, v.chapter, v.verse, v.text) for v in verses])  # fmt: skip
        meta = {"edition": edition, "source_file": source.name,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "permission": permission, "verse_count": str(len(verses))}  # fmt: skip
        conn.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
    conn.close()
    tmp.replace(db)
    return db


MIN_VERSES, MIN_BOOKS = 30_000, 66  # a whole Bible; anything less is refused, never half-imported


def import_bible(source: Path, edition: str, permission: str) -> ImportReport:
    """Read a whole Bible (PDF in the ESV layout, or an eBible.org *_vpl.txt) and store it for this computer.
    Raises ValueError (nothing stored) if the file does not hold a complete Bible."""
    if source.suffix.lower() == ".pdf":
        verses, rep = parse_esv_pdf_text(pdf_text(source))
    else:
        verses = parse_vpl(source, edition)
        rep = ImportReport(verses=len(verses), books=len({v.book for v in verses}))
    for v in verses:
        object.__setattr__(v, "edition", edition)
    if rep.books < MIN_BOOKS or rep.verses < MIN_VERSES:
        raise ValueError(
            f"This file does not look like a complete Bible ({rep.books} books, {rep.verses} verses found). "
            "Nothing was imported."
        )
    save_imported(verses, edition, source, permission)
    return rep


def esv_search_folders() -> list[Path]:
    """Where a church computer keeps its own ESV copy for automatic import (owner request 2026-11-13): the app data
    Bible folder, the app's own folder, the folder that holds it (e.g. /Volumes/Projects/Mac/ESV Bible.pdf), and this
    system's edition folders (owner 2026-11-14: the ESV is in editions/<church>/<mac|windows>/, never in git;
    the free edition has none)."""
    import sys  # noqa: PLC0415

    from churchtranslate.paths import data_dir  # noqa: PLC0415

    app_folder = Path(__file__).resolve().parents[3]
    system = "windows" if sys.platform == "win32" else "mac"
    editions = sorted(p for p in (app_folder / "editions").glob(f"*/{system}") if p.is_dir())
    from churchtranslate.install import resource  # noqa: PLC0415

    bundled = resource("bible")  # installed private church edition (step 18)
    return [data_dir() / "bible", *([bundled] if bundled else []), app_folder, app_folder.parent, *editions]


def find_esv_source() -> Path | None:
    import os  # noqa: PLC0415

    if (env := os.environ.get("CT_ESV_PDF")) and Path(env).is_file():
        return Path(env)
    for folder in esv_search_folders():
        try:
            hits = sorted(p for p in folder.glob("*.pdf") if "esv" in p.name.lower() and not p.name.startswith("._"))
        except OSError:
            continue
        if hits:
            return hits[0]
    return None


def auto_import_esv() -> str:
    """Import the church's ESV once, at startup, if it is not imported yet and its PDF is in a known folder.
    Never raises: the app works with KJV until it succeeds. Returns what happened (logged)."""
    import logging  # noqa: PLC0415

    log = logging.getLogger(__name__)
    if imported_db("esv").exists():
        return "already imported"
    from churchtranslate.install import resource  # noqa: PLC0415

    bundled = resource("bible", "imported_esv.sqlite")
    if bundled is not None and bundled.is_file():  # installed private church edition: imported when it was built
        import shutil  # noqa: PLC0415

        imported_db("esv").parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundled, imported_db("esv"))
        log.info("ESV copied from the installed app (%s)", bundled)
        return "copied from the installed app"
    src = find_esv_source()
    if src is None:
        return "no ESV file found"
    try:
        rep = import_bible(src, "esv", f"imported automatically at startup from the church's own copy: {src.name}")
    except Exception as exc:  # noqa: BLE001 - KJV stays in use; shown in Settings
        log.warning("ESV automatic import from %s failed: %s", src, exc)
        return f"failed: {exc}"
    log.info("ESV imported automatically from %s: %d verses", src, rep.verses)
    return f"imported {rep.verses} verses from {src.name}"
