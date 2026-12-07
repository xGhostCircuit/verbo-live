"""English -> Russian Synodal verse numbering (B3: "Psalm 68 = Синодальный Псалом 67").

Uses the UBS/Paratext versification files (MIT, data/bible/versification/):
`eng.vrs` maps English numbering to the common "original" (org) numbering, and
`rso.vrs` maps Russian Synodal to org. English -> org -> Synodal.

The bundled Synodal text (eBible.org, canon only) differs from rso.vrs in three
places, found by comparing every chapter's verse count (tests check this stays true):
- Daniel 3: the deuterocanonical additions (rso 3:24-90) are omitted and rso 3:91-100
  is numbered 3:24-33, as Protestant Synodal printings do.
- Proverbs 18: numbered like org (24 verses), not rso (25).
- Psalm 114: 9 verses; verse 9 is org Psalm 116:9 (rso.vrs folds it into verse 8).
Verse 0 is a psalm title; in Synodal the title is usually part of verse 1.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from churchtranslate.paths import bundled_data

VRS_DIR = bundled_data("bible", "versification")

Verse = tuple[str, int, int]  # (book code, chapter, verse)

_REF = re.compile(r"([0-9A-Z]{3}) (\d+):(\d+)(?:-(\d+))?")


def _expand(token: str) -> list[Verse]:
    m = _REF.fullmatch(token.strip())
    if not m:
        raise ValueError(f"bad versification reference: {token!r}")
    book, ch, v1 = m[1], int(m[2]), int(m[3])
    v2 = int(m[4]) if m[4] else v1
    return [(book, ch, v) for v in range(v1, v2 + 1)]


def parse_vrs(path: Path) -> tuple[dict[str, list[int]], list[tuple[list[Verse], list[Verse]]]]:
    """(max verse per chapter per book, mapping lines as (left verses, right verses))."""
    counts: dict[str, list[int]] = {}
    mappings: list[tuple[list[Verse], list[Verse]]] = []
    for raw in path.read_text("utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        if "=" in line:
            left, right = line.split("=", 1)
            if re.search(r"\b(ESG|DAG|1ES|2ES|TOB|JDT|WIS|SIR|BAR|LJE|S3Y|SUS|BEL|1MA|2MA|3MA|MAN)\b", line):
                continue  # deuterocanonical books (sub-verse letters like 1:1a): not in the canon-only text
            mappings.append((_expand(left), _expand(right)))
            continue
        parts = line.split()
        if re.fullmatch(r"[0-9A-Z]{3}", parts[0]) and all(":" in p for p in parts[1:]):
            counts[parts[0]] = [int(p.split(":")[1]) for p in parts[1:]]
    return counts, mappings


def _pairs(left: list[Verse], right: list[Verse]) -> list[tuple[Verse, Verse, bool]]:
    """(left, right, weak). Unequal ranges align from the END: rso "PSA 89:2-6 = PSA 90:1-6" means
    89:2..6 = 90:2..6, and the extra 90:1 also touches 89:2 (weak: used only if nothing else maps it;
    here another line maps 90:1 to 89:1, which the text confirms)."""
    if len(left) == len(right):
        return [(a, b, False) for a, b in zip(left, right, strict=True)]
    if len(left) == 1:
        return [(left[0], r, False) for r in right]
    if len(right) == 1:
        return [(lv, right[0], False) for lv in left]
    n = min(len(left), len(right))
    out = [(a, b, False) for a, b in zip(left[-n:], right[-n:], strict=True)]
    out += [(a, right[-n], True) for a in left[:-n]] + [(left[-n], b, True) for b in right[:-n]]
    return out


@lru_cache(maxsize=1)
def _tables() -> tuple[dict[Verse, list[Verse]], dict[Verse, list[Verse]]]:
    """(english -> org, org -> synodal-as-bundled)."""
    _, eng_maps = parse_vrs(VRS_DIR / "eng.vrs")
    _, rso_maps = parse_vrs(VRS_DIR / "rso.vrs")
    eng_to_org: dict[Verse, list[Verse]] = {}
    weak: list[tuple[Verse, Verse]] = []
    for left, right in eng_maps:
        for e, o, is_weak in _pairs(left, right):
            if is_weak:
                weak.append((e, o))
            elif o not in eng_to_org.setdefault(e, []):
                eng_to_org[e].append(o)
    for e, o in weak:
        eng_to_org.setdefault(e, [o])
    org_to_syn: dict[Verse, list[Verse]] = {}
    weak = []
    for left, right in rso_maps:
        for s, o, is_weak in _pairs(left, right):
            if is_weak:
                weak.append((o, s))
            elif s not in org_to_syn.setdefault(o, []):
                org_to_syn[o].append(s)
    for o, s in weak:
        org_to_syn.setdefault(o, [s])
    # edition overrides (see module docstring)
    for v in range(24, 34):
        org_to_syn[("DAN", 3, v)] = [("DAN", 3, v)]
    for v in range(1, 25):
        org_to_syn[("PRO", 18, v)] = [("PRO", 18, v)]
    org_to_syn[("PSA", 116, 9)] = [("PSA", 114, 9)]
    return eng_to_org, org_to_syn


def _verified_overrides() -> dict[Verse, list[Verse]]:
    """English verse -> Synodal verse(s), where the .vrs files are wrong for the bundled text.

    Found by cross-checking every verse against an independent mapping (CrossWire SWORD, used
    only at development time) and settled by reading the Synodal text, e.g. English Ps 90:1
    "Lord, thou hast been our dwelling place" is Synodal 89:2 «Господи! Ты нам прибежище»
    (89:1 is the title). An empty list means the verse has no Synodal equivalent.
    """
    o: dict[Verse, list[Verse]] = {
        ("1SA", 20, 42): [("1SA", 20, 42), ("1SA", 20, 43)],  # «…а Ионафан возвратился в город» is 20:43
        ("NEH", 7, 67): [("NEH", 7, 67)],
        ("NEH", 7, 68): [("NEH", 7, 68)],
        ("PSA", 87, 1): [("PSA", 86, 2)],  # 86:1 is the title only
        ("PSA", 90, 5): [("PSA", 89, 6)],
        ("PSA", 90, 6): [("PSA", 89, 6)],  # Synodal joins English 90:5-6
        ("SNG", 1, 1): [],  # English title verse; Synodal 1:1 is English 1:2
        ("ISA", 3, 19): [("ISA", 3, 19)],
        ("ISA", 3, 20): [("ISA", 3, 19)],  # Synodal joins English 3:19-20
        ("ISA", 63, 19): [("ISA", 63, 19)],
        ("ISA", 64, 1): [("ISA", 64, 1)],
        ("DAN", 5, 31): [("DAN", 5, 31)],
        ("ACT", 19, 41): [("ACT", 19, 40)],  # Synodal joins English 19:40-41
        ("2CO", 13, 13): [("2CO", 13, 12)],  # Synodal joins English 13:12-13
        ("2CO", 13, 14): [("2CO", 13, 13)],
    }
    o |= {("PSA", 90, v): [("PSA", 89, v + 1)] for v in range(1, 5)}
    o |= {("ISA", 3, v): [("ISA", 3, v)] for v in range(16, 19)}
    o |= {("ISA", 3, v): [("ISA", 3, v - 1)] for v in range(21, 27)}
    o |= {("DAN", 6, v): [("DAN", 6, v)] for v in range(1, 29)}  # Synodal Daniel 5-6 follows English here
    return o


VERIFIED_OVERRIDES = _verified_overrides()


def to_synodal(book: str, chapter: int, verse: int) -> list[Verse]:
    """Synodal verse(s) for an English-numbered verse. Usually one; a few English verses share
    a Synodal verse or span two; [] = no Synodal equivalent (never guessed)."""
    if (book, chapter, verse) in VERIFIED_OVERRIDES:
        return list(VERIFIED_OVERRIDES[(book, chapter, verse)])
    eng_to_org, org_to_syn = _tables()
    out: list[Verse] = []
    for o in eng_to_org.get((book, chapter, verse), [(book, chapter, verse)]):
        for syn in org_to_syn.get(o, [o]):
            s = (syn[0], syn[1], 1) if syn[2] == 0 else syn  # a title maps into verse 1 of the Synodal text
            if s not in out:
                out.append(s)
    return out


def chapter_to_synodal(book: str, chapter: int) -> int:
    """Synodal chapter for an English chapter reference without a verse (Psalm 68 -> 67, Psalm 10 -> 9)."""
    for v in (1, 2):  # Song of Songs 1:1 has no Synodal verse; 1:2 does
        if syn := to_synodal(book, chapter, v):
            return syn[0][1]
    return chapter
