"""Russian → English Bible (step RE4): Russian references, Synodal → English numbering, English text, prompt, checks.

Reference phrases marked "real" are copied from the recognized Russian sermon (a Russian-speaking partner church,
YouTube ru-sermon-T, data/eval/ru_en_re1). Translator = TEST FIXTURE (FakeTranslator), not a real model. The ESV
layout test uses a SYNTHETIC page written in the same layout as the owner's PDF with KJV (public-domain) words; the
real ESV PDF is tested only when CT_ESV_PDF points to it (it is not in the repository).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from churchtranslate.bible.context_ru_en import (
    build_context_ru_en,
    number_equivalents_ru_en,
    scripture_block_ru_en,
)
from churchtranslate.bible.english import (
    KJV_SHA256,
    KJV_SOURCE,
    EnglishBible,
    EnglishVerse,
    ImportedBible,
    KjvBible,
    chapter_to_english,
    to_english,
)
from churchtranslate.bible.importer import import_bible, parse_esv_pdf_text, save_imported
from churchtranslate.bible.references_ru import RuReferenceTracker, find_references_ru, number_ru
from churchtranslate.bible.versification import to_synodal
from churchtranslate.contracts import FinalTranscriptSegment, TranslationStatus
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.ru_en import RuEnTranslationService, RuThoughtGrouper
from churchtranslate.translation.ru_en_verify import check_ru_en
from tests.conftest import FakeTranslator


def labels(text: str) -> list[str]:
    return [r.label_ru for r in find_references_ru(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Евреям 5, 8 -9.", ["Послание к Евреям 5:8-9"]),  # real
        ("Итак, простите, Римлянам 5 ,14.", ["Послание к Римлянам 5:14"]),  # real
        ("Вот давайте прочитаем Осия, 2 глава, 14 стиха.", ["Осия 2:14"]),  # real
        ("Иеремия, 23 глава, 5 стих.", ["Иеремия 23:5"]),  # real
        ("Книга пророка Исаии, 53 глава, 11 -12 стихи.", ["Исаия 53:11-12"]),  # real
        ("Откроем послание к Римлянам, 5 глава, 14 стих.", ["Послание к Римлянам 5:14"]),
        ("Иоанна 3:16", ["Евангелие от Иоанна 3:16"]),
        ("в 3 главе Евангелия от Иоанна", ["Евангелие от Иоанна 3"]),
        ("в пятой главе послания к Римлянам", ["Послание к Римлянам 5"]),
        ("в 22 псалме сказано", ["Псалом 22"]),
        ("двадцать второй псалом", ["Псалом 22"]),
        ("третья книга Царств, 19 глава", ["3-я книга Царств 19"]),  # Synodal 3 Царств = English 1 Kings
        ("1 Коринфянам 13, 4-7", ["1-е послание к Коринфянам 13:4-7"]),
        ("1 Иоанна 1:9", ["1-е послание Иоанна 1:9"]),
        ("Матфея 5, 3-12", ["Евангелие от Матфея 5:3-12"]),
        ("Откровение 21:4", ["Откровение 21:4"]),
        # not references
        ("Иуда 1 из двенадцати предал Его", []),
        ("Иаков 12 сыновей имел", []),
        ("Он прожил 5 лет и 3 года", []),
        ("книга Бытие, книга Исход, четыре книги Царств", []),  # real: books named, no chapter
        ("Римлянам 99:1", []),  # no such chapter
    ],
)
def test_russian_references(text, expected):
    assert labels(text) == expected


def test_russian_number_words():
    assert [number_ru(x) for x in ("5", "5-я", "пятая", "двадцать третий", "сто девятнадцатый", "три")] == [
        5, 5, 5, 23, 119, 3,
    ]  # fmt: skip


def test_tracker_resolves_follow_ups_but_never_guesses_a_book():
    t = RuReferenceTracker()
    assert [r.label_ru for r in t.scan("Откроем послание к Римлянам, 5 глава, 14 стих.")] == [
        "Послание к Римлянам 5:14"
    ]
    follow = t.scan("Посмотрите 17 стих.")
    assert [r.label_ru for r in follow] == ["Послание к Римлянам 5:17"] and follow[0].relative
    assert [r.label_ru for r in t.scan("Пятая глава, 8 -9 стих.")] == ["Послание к Римлянам 5:8-9"]
    # real: a misheard book («Кремлянам») must not be replaced by the previous book
    t2 = RuReferenceTracker()
    t2.scan("Евреям 5, 8 -9.")
    assert t2.scan("посмотрите послание к Кремлянам, 5 глава, 14 стих.") == []
    # real: «эти 50-е главы» = "the chapters in the 50s", not chapter 50
    found = t2.scan("Когда мы читаем эти 50 -е главы, наш любимый 53 -й глава Исаии")
    assert [r.label_ru for r in found] == ["Исаия 53"]


def test_a_chapter_without_a_book_long_after_the_last_book_is_not_resolved():
    """Real: «это 9 глава 6 стих» (Isaiah 9:6) came many thoughts after «Иеремия, 23 глава, 5 стих»."""
    t = RuReferenceTracker()
    t.scan("Иеремия, 23 глава, 5 стих.")
    for _ in range(5):
        t.scan("Христос – это не просто царь, друзья.")
    assert t.scan("это 9 глава 6 стих, друзья") == []


@pytest.mark.parametrize(
    ("synodal", "english"),
    [
        (("PSA", 22, 1), [("PSA", 23, 1)]),  # Псалом 22 = Psalm 23
        (("PSA", 50, 3), [("PSA", 51, 1)]),  # title verses shift the numbers
        (("PSA", 50, 1), []),  # a psalm title: no English verse, never guessed
        (("ROM", 5, 14), [("ROM", 5, 14)]),
        (("2CO", 13, 13), [("2CO", 13, 14)]),
        (("MAL", 4, 1), [("MAL", 4, 1)]),
    ],
)
def test_synodal_to_english_numbering(synodal, english):
    assert to_english(*synodal) == english


def test_synodal_to_english_is_the_inverse_of_english_to_synodal():
    for book, ch, v in [("PSA", 23, 1), ("PSA", 51, 10), ("JHN", 3, 16), ("ISA", 9, 6), ("ACT", 19, 41)]:
        for syn in to_synodal(book, ch, v):
            assert (book, ch, v) in to_english(*syn)
    assert chapter_to_english("PSA", 22) == 23 and chapter_to_english("ROM", 5) == 5


def test_bundled_kjv_is_the_verified_file_and_reads_the_canon():
    assert hashlib.sha256(KJV_SOURCE.read_bytes()).hexdigest() == KJV_SHA256
    kjv = KjvBible()
    assert kjv.count() == 31102  # 66 books; the Apocrypha in the same file is not read
    v = kjv.verses("PSA", 23, 1, 1)[0]
    assert "The LORD is my shepherd" in v.text and "[" not in kjv.verses("GEN", 1, 2, 2)[0].text


def test_esv_is_used_when_imported_and_kjv_is_shown_otherwise(tmp_path):
    bible = EnglishBible("esv")
    assert bible.active == "kjv" and bible.fallback  # not imported on this computer
    src = tmp_path / "mini.txt"
    src.write_text("ROM 5:14 SYNTHETIC verse text for the test.\n", "utf-8")
    save_imported([EnglishVerse("ROM", 5, 14, "SYNTHETIC verse text for the test.", "esv")], "esv", src, "test")
    bible = EnglishBible("esv")
    assert bible.active == "esv" and not bible.fallback
    assert bible.verses("ROM", 5, 14, 14)[0].text.startswith("SYNTHETIC")
    assert ImportedBible("esv").meta()["permission"] == "test"
    assert EnglishBible("kjv").active == "kjv"


def test_incomplete_bible_is_refused_and_nothing_is_stored(tmp_path):
    src = tmp_path / "part.txt"
    src.write_text("GEN 1:1 In the beginning God created the heaven and the earth.\n", "utf-8")
    with pytest.raises(ValueError, match="complete Bible"):
        import_bible(src, "esv", "test")
    assert not ImportedBible("esv").available()


# Same layout as the owner's PDF (pdftotext output): book line, chapter links, heading, "C:1", glued verse numbers,
# footnote markers, a psalm title, a section heading, and a Footnotes section. Words: KJV (public domain).
SYNTHETIC_PAGE = """\fGENESIS
Chapter 1
Chapter 2
The Creation
1:1 In the beginning God created the heaven and the
earth.[1] 2And the earth was without form, and void; and
darkness was upon the face of the deep.
2:1 Thus the heavens and the earth were finished.
Footnotes
[1] 1:1 a note
\fPSALMS
Chapter 1
Chapter 2
Chapter 3
Chapter 4
Chapter 5
Chapter 6
Chapter 7
Chapter 8
Chapter 9
Chapter 10
Chapter 11
Chapter 12
Chapter 13
Chapter 14
Chapter 15
Chapter 16
Chapter 17
Chapter 18
Chapter 19
Chapter 20
Chapter 21
Chapter 22
Chapter 23
The LORD Is My Shepherd
A Psalm of David.
23:1 The LORD is my shepherd; I shall not want.
2He maketh me to lie down in green pastures:
he leadeth me beside the still waters.
Footnotes
"""


def test_pdf_layout_parser_on_a_synthetic_page():
    verses, rep = parse_esv_pdf_text(SYNTHETIC_PAGE)
    d = {(v.book, v.chapter, v.verse): v.text for v in verses}
    assert d[("GEN", 1, 1)] == "In the beginning God created the heaven and the earth."  # footnote marker removed
    assert d[("GEN", 1, 2)].endswith("upon the face of the deep.")
    assert d[("GEN", 2, 1)].startswith("Thus the heavens")
    assert d[("PSA", 23, 1)] == "The LORD is my shepherd; I shall not want."  # heading + title dropped
    assert d[("PSA", 23, 2)] == "He maketh me to lie down in green pastures: he leadeth me beside the still waters."
    assert "GEN" not in rep.missing_books


@pytest.mark.skipif(not os.environ.get("CT_ESV_PDF"), reason="the owner's ESV PDF is not in the repository")
def test_owners_esv_pdf_imports_completely():
    rep = import_bible(Path(os.environ["CT_ESV_PDF"]), "esv", "owner")
    assert rep.books == 66 and rep.verses >= 31_080
    v = EnglishBible("esv").verses("JHN", 3, 16, 16)[0]
    assert v.edition == "esv" and v.text.startswith("“For God so loved the world")


def test_russian_chapter_comma_verse_is_two_numbers_not_one():
    """Real: «Евреям 5, 8 -9» — the comma separates chapter and verse (Russian has no thousands comma)."""
    assert not [f for f in check_ru_en("Евреям 5, 8 -9.", "Hebrews 5:8-9.") if f.code == "number_missing"]
    assert [f for f in check_ru_en("Евреям 5, 8 -9.", "Hebrews 5:8.") if f.code == "number_missing"]
    # real (RE4 clip): space before the comma
    assert not [
        f
        for f in check_ru_en("Итак, простите, Римлянам 5 ,14.", "So, sorry, Romans 5:14.")
        if f.code == "number_missing"
    ]


def test_prompt_gives_english_numbers_and_text_and_checks_accept_renumbered_psalms():
    refs = find_references_ru("Псалом 22, 1 стих")
    ctx = build_context_ru_en(refs, EnglishBible("kjv"))
    block = scripture_block_ru_en(ctx, "kjv")
    assert 'Russian «Псалом 22:1» = English "Psalm 23:1"' in block and "English numbering differs" in block
    assert "The LORD is my shepherd" in block and "King James Version" in block
    eq = number_equivalents_ru_en(ctx)
    ok = check_ru_en("Псалом 22, 1 стих", "Psalm 23, verse 1", equivalents=eq)
    assert not [f for f in ok if f.code == "number_missing"]
    bad = check_ru_en("Псалом 22, 1 стих", "Psalm 24, verse 1", equivalents=eq)
    assert [f for f in bad if f.code == "number_missing"]


def seg(i: int, text: str) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=i * 3.0, end_s=i * 3.0 + 2, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


async def test_service_gives_the_translator_the_english_verse_and_records_it():
    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    fake = FakeTranslator()
    svc = RuEnTranslationService(fake, TranslationSettings(), emit, EnglishBible("esv"))  # ESV not imported -> KJV
    svc.start()
    g = RuThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for t in g.add(seg(0, "Итак, простите, Римлянам 5 ,14.")):
        await svc.submit(t)
    await svc.drain()
    t = out[0]
    assert t.status == TranslationStatus.TRANSLATED
    s = t.scripture[0]
    assert (s.syn_ref, s.en_ref, s.english_edition) == ("Послание к Римлянам 5:14", "Romans 5:14", "kjv")
    assert s.english_text and "death reigned from Adam to Moses" in s.english_text[0]
    user = next(m for m in fake.calls if "interpreter" in m[0]["content"])[1]["content"]
    assert 'English "Romans 5:14"' in user and "death reigned from Adam to Moses" in user


def test_esv_is_imported_automatically_from_a_known_folder_once(tmp_path, monkeypatch):
    """Owner request: church-edition computers import their own ESV at startup. SYNTHETIC complete-Bible file
    built from the bundled KJV (public domain) stands in for the ESV PDF."""
    from churchtranslate.bible import importer  # noqa: PLC0415

    folder = tmp_path / "church"
    folder.mkdir()
    monkeypatch.setattr(importer, "esv_search_folders", lambda: [folder])
    monkeypatch.delenv("CT_ESV_PDF", raising=False)
    assert importer.auto_import_esv() == "no ESV file found"
    (folder / "._ESV Bible.pdf").write_bytes(b"")  # macOS metadata file: ignored
    (folder / "notes.pdf").write_bytes(b"")
    (folder / "ESV Bible.pdf").write_bytes(b"")
    assert importer.find_esv_source() == folder / "ESV Bible.pdf"
    fake = folder / "My ESV Bible_vpl.txt"
    fake.write_bytes(KJV_SOURCE.read_bytes())
    monkeypatch.setattr(importer, "find_esv_source", lambda: fake)
    assert importer.auto_import_esv().startswith("imported")
    assert EnglishBible("esv").active == "esv"
    assert importer.auto_import_esv() == "already imported"  # once, not at every start


def test_esv_is_also_found_in_this_systems_edition_folders():
    """Owner 2026-11-14: church editions keep the ESV PDF in editions/<church>/<mac|windows>/ (not in git)."""
    import sys  # noqa: PLC0415

    from churchtranslate.bible import importer  # noqa: PLC0415

    folders = [str(f).replace("\\", "/") for f in importer.esv_search_folders()]
    system = "windows" if sys.platform == "win32" else "mac"
    other = "mac" if system == "windows" else "windows"
    root = Path(importer.__file__).resolve().parents[3] / "editions"
    for church in sorted(p.name for p in root.glob("*") if p.is_dir()):
        assert any(f.endswith(f"editions/{church}/{system}") for f in folders) == (root / church / system).is_dir()
        assert not any(f.endswith(f"editions/{church}/{other}") for f in folders)


def test_a_book_named_without_a_chapter_is_used_by_the_next_chapter():
    """Church recording Untitled3 (2026-11-18): book, chapter and verse came in three sentences; 2 Peter 2:10 was
    missed. Owner 2026-11-19: link «стих 10» to the book and chapter said in words."""
    t = RuReferenceTracker()
    assert t.scan("Сегодня мы продолжаем нашу беседу по второму посланию Петра.") == []
    assert [r.label_ru for r in t.scan("Мы все еще на второй главе.")] == ["2-е послание Петра 2"]
    assert [r.label_ru for r in t.scan("Если в прошлый раз мы начали обзор с 10 по 22 стих.")] == [
        "2-е послание Петра 2:10-22"]  # fmt: skip
    refs = t.scan("В 10 стихе апостол Петр пишет... они идут вслед скверных похотей плоти.")
    assert [(r.book, r.chapter, r.verse_start) for r in refs] == [("2PE", 2, 10)]


def test_a_bare_word_or_an_old_book_mention_never_makes_a_reference():
    t = RuReferenceTracker()
    assert t.scan("Каков же исход этой истории?") == []  # «исход» = outcome: no book word, no number
    assert t.scan("Мы на второй главе.") == []
    t2 = RuReferenceTracker()
    t2.scan("Книга Исход очень важна.")
    for _ in range(4):
        t2.scan("Он говорит о любви.")
    assert t2.scan("Пятая глава.") == []  # named too long ago
