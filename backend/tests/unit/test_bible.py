"""Synodal Bible data, English->Synodal numbering, and reference detection (step 8)."""

import hashlib
from pathlib import Path

import pytest

from churchtranslate.bible.books import BOOKS, BY_CODE
from churchtranslate.bible.references import ReferenceTracker, find_references, word_number
from churchtranslate.bible.store import SOURCE, SOURCE_SHA256, SynodalBible, parse_source
from churchtranslate.bible.versification import VRS_DIR, chapter_to_synodal, parse_vrs, to_synodal


@pytest.fixture(scope="module")
def text() -> dict[tuple[str, int, int], str]:
    return {(v.book, v.chapter, v.verse): v.text for v in parse_source()}


def test_bundled_source_is_the_verified_public_domain_file() -> None:
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256


def test_source_has_66_books_and_every_verse(text: dict) -> None:
    assert len({b for b, _, _ in text}) == 66 == len(BOOKS)
    assert len(text) == 31169
    assert text[("JHN", 3, 16)].startswith("Ибо так возлюбил Бог мир")


# English verse -> Synodal verse, each settled by reading the Synodal text (see versification.py).
VERIFIED = [
    (("PSA", 68, 1), [("PSA", 67, 2)]),  # owner's example: Psalm 68 = Синодальный Псалом 67
    (("PSA", 23, 1), [("PSA", 22, 1)]),  # «Псалом Давида. Господь — Пастырь мой»
    (("PSA", 10, 1), [("PSA", 9, 22)]),
    (("PSA", 51, 1), [("PSA", 50, 3)]),  # «Помилуй меня, Боже» after a two-verse title
    (("PSA", 90, 1), [("PSA", 89, 2)]),  # «Господи! Ты нам прибежище»
    (("PSA", 90, 6), [("PSA", 89, 6)]),
    (("PSA", 90, 7), [("PSA", 89, 7)]),
    (("PSA", 119, 105), [("PSA", 118, 105)]),
    (("PSA", 147, 12), [("PSA", 147, 1)]),
    (("PSA", 116, 9), [("PSA", 114, 9)]),
    (("ROM", 16, 25), [("ROM", 14, 24)]),
    (("NUM", 12, 16), [("NUM", 13, 1)]),
    (("1SA", 20, 42), [("1SA", 20, 42), ("1SA", 20, 43)]),
    (("ISA", 3, 16), [("ISA", 3, 16)]),
    (("ISA", 3, 26), [("ISA", 3, 25)]),
    (("ISA", 64, 1), [("ISA", 64, 1)]),  # «О, если бы Ты расторг небеса»
    (("DAN", 4, 1), [("DAN", 3, 31)]),
    (("DAN", 6, 1), [("DAN", 6, 1)]),
    (("PRO", 13, 14), [("PRO", 13, 15)]),  # Synodal 13:14 is a Septuagint-only verse
    (("PRO", 18, 24), [("PRO", 18, 24)]),
    (("ACT", 19, 41), [("ACT", 19, 40)]),
    (("2CO", 13, 14), [("2CO", 13, 13)]),
    (("REV", 12, 18), [("REV", 13, 1)]),
    (("JHN", 3, 16), [("JHN", 3, 16)]),
    (("SNG", 1, 1), []),  # English title verse has no Synodal verse: never guessed
    (("SNG", 1, 2), [("SNG", 1, 1)]),
]


@pytest.mark.parametrize(("eng", "syn"), VERIFIED)
def test_verified_mappings(eng: tuple[str, int, int], syn: list) -> None:
    assert to_synodal(*eng) == syn


def test_chapter_references() -> None:
    assert chapter_to_synodal("PSA", 68) == 67
    assert chapter_to_synodal("PSA", 23) == 22
    assert chapter_to_synodal("PSA", 9) == chapter_to_synodal("PSA", 10) == 9
    assert chapter_to_synodal("PSA", 148) == 148
    assert chapter_to_synodal("SNG", 1) == 1
    assert chapter_to_synodal("JHN", 3) == 3


def test_every_english_verse_maps_to_an_existing_synodal_verse(text: dict) -> None:
    counts, _ = parse_vrs(VRS_DIR / "eng.vrs")
    reached = set()
    for b in BOOKS:
        for ch, n in enumerate(counts[b.code], start=1):
            for v in range(1, n + 1):
                syn = to_synodal(b.code, ch, v)
                assert syn or (b.code, ch, v) == ("SNG", 1, 1), (b.code, ch, v)
                for s in syn:
                    assert s in text, f"{b.code} {ch}:{v} -> {s} not in the Synodal text"
                reached.update(syn)
    # Only psalm titles and Septuagint-only verses have no English counterpart.
    unreached = {k for k in set(text) - reached if not (k[0] == "PSA" and k[2] in (1, 2))}
    assert unreached == {("JOS", 24, 34), ("JOS", 24, 35), ("JOS", 24, 36), ("PRO", 4, 28), ("PRO", 4, 29),
                         ("PRO", 13, 14)}  # fmt: skip


def test_synodal_kingdoms_names() -> None:
    assert BY_CODE["1SA"].ru == "1-я книга Царств" and BY_CODE["1SA"].ru_short == "1 Цар"
    assert BY_CODE["1KI"].ru == "3-я книга Царств" and BY_CODE["1KI"].ru_short == "3 Цар"


def test_store_builds_once_and_reads(tmp_path: Path) -> None:
    bible = SynodalBible(tmp_path / "b.sqlite")
    assert bible.count() == 31169
    v = bible.verse("PSA", 22, 1)
    assert v and "Пастырь" in v.text
    assert len(bible.chapter("PSA", 22)) == 6
    assert bible.chapters("PSA") == 150
    assert bible.verse("JHN", 3, 99) is None
    assert any(r.book == "JHN" for r in bible.search("так возлюбил Бог мир"))
    # a second instance reuses the database (no rebuild needed)
    assert SynodalBible(tmp_path / "b.sqlite").count() == 31169


@pytest.mark.parametrize(
    ("spoken", "labels"),
    [
        ("Turn with me to John 3:16.", ["John 3:16"]),
        ("Open your Bibles to Romans chapter 8, verse 28.", ["Romans 8:28"]),
        ("First Corinthians 13:4-7 says love is patient", ["1 Corinthians 13:4-7"]),
        ("Psalm 68", ["Psalm 68"]),
        ("Let's read the 23rd Psalm together.", ["Psalm 23"]),
        ("the third chapter of John", ["John 3"]),
        ("John three sixteen", ["John 3:16"]),
        ("Psalm one hundred and nineteen verse one hundred and five", ["Psalm 119:105"]),
        ("in Genesis 1, verses 1 through 3", ["Genesis 1:1-3"]),
        ("Romans 8 verse 28 and 29", ["Romans 8:28-29"]),
        ("second Timothy 3 16", ["2 Timothy 3:16"]),
        ("In John 3:16 and then 1 John 4:8", ["John 3:16", "1 John 4:8"]),
        ("Rom 8:28", ["Romans 8:28"]),
        ("Song of Solomon 2:4", ["Song of Solomon 2:4"]),
        # not references
        ("Mark two times on the calendar.", []),
        ("Dan 3 kids came.", []),
        ("John 3:99", []),
        ("That was my job 14 years ago, said Mark.", []),
        ("We read in acts 2 of the play.", []),
    ],
)
def test_reference_detection(spoken: str, labels: list[str]) -> None:
    assert [r.label for r in find_references(spoken)] == labels


def test_tracker_resolves_follow_up_references() -> None:
    tr = ReferenceTracker()
    assert tr.scan("Look at verse 16.") == []  # nothing to refer back to
    steps = [("Turn to John chapter 3.", "John 3"), ("Look at verse 16.", "John 3:16"),
             ("And the next verse says", "John 3:17"), ("verses 18 to 20", "John 3:18-20"),
             ("Now chapter 4.", "John 4"), ("verse 2", "John 4:2")]  # fmt: skip
    for spoken, label in steps:
        assert [r.label for r in tr.scan(spoken)] == [label]
    assert tr.last is not None and tr.last.relative


def test_word_numbers() -> None:
    assert word_number("twenty-three") == 23
    assert word_number("one hundred and nineteen") == 119
    assert word_number("23rd") == 23
    assert word_number("third") == 3
    assert word_number("twenty first") == 21
