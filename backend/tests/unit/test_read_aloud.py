"""A verse read aloud is spoken in the listeners' Bible (owner 2026-11-18: "when the speaker reads a Bible text, it
will automatically read that Bible text in English ESV"). Real words from YouTube ru-sermon-A (1 Samuel 17)."""

from __future__ import annotations

import pytest

from churchtranslate.bible.english import EnglishBible
from churchtranslate.bible.read_aloud import READ_SHARE, quoted, read_share
from churchtranslate.bible.references_ru import RuReferenceTracker, find_references_ru
from churchtranslate.bible.store import SynodalBible
from churchtranslate.contracts import FinalTranscriptSegment, TranslationStatus
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.ru_en import RuEnTranslationService, RuThoughtGrouper
from tests.conftest import FakeTranslator

# what Whisper heard while the pastor read (no punctuation, his comments mixed in)
READ = {
    26: "кто убьет этого филистимлянина и снимет поношение с Израиля ибо кто этот не обрезанный филистимлянин что так "
    "поносит воинство Бога живого",
    29: "и 29 стих и сказал да ведь что же это я сделал не слова ли это того филистимлянина который говорил друзья",
    33: "а в 33 стихе написано что и саул и сказал саул давиду не можешь ты идти против этого филистимлянина чтобы "
    "сразиться с ним ибо ты еще юноша а он воин",
    37: "Бог 37 стих и сказал Давид Господь который избавил меня от льва и медведя избавит меня от руки этого "
    "филистимлянина",
}
COMMENT = "Друзья, если вы посмотрите в истории, какие были шлема, голова точно вся закрыта была. И сказал он мне"


@pytest.mark.parametrize("verse", sorted(READ))
def test_a_verse_read_aloud_is_recognized_by_its_words(verse):
    text = SynodalBible().verse("1SA", 17, verse).text  # type: ignore[union-attr]
    assert read_share(text, READ[verse]) >= READ_SHARE


def test_commentary_and_neighbouring_verses_are_not_taken_for_reading():
    b = SynodalBible()
    for v in (27, 28, 30, 31, 32, 34, 35, 36):
        text = b.verse("1SA", 17, v).text  # type: ignore[union-attr]
        assert all(read_share(text, spoken) < READ_SHARE for spoken in READ.values()), v
    assert read_share(b.verse("1SA", 17, 26).text, COMMENT) < READ_SHARE  # type: ignore[union-attr]


def test_whispers_book_and_follow_up_references_of_that_sermon_are_found():
    """«Первая книга Царь» (Whisper for «Царств»), then «17 глава … 26 стих» without the book."""
    tr = RuReferenceTracker()
    assert [(r.book, r.chapter) for r in tr.scan("Первая книга Царь, 17 глава и немного контекста.")] == [("1SA", 17)]
    found = tr.scan("Это 17 глава, мы прочитаем с вами 26 стих и сказал Давид людям")
    assert ("1SA", 17, 26) in [(r.book, r.chapter, r.verse_start) for r in found]
    assert [(r.chapter, r.verse_start) for r in tr.scan(READ[37])] == [(17, 37)]
    assert find_references_ru("первый царь Израиля правил 40 лет") == []  # «царь» alone is not a book
    assert find_references_ru("Он стал царь. 5 глава") == []


def test_quoted_needs_most_of_the_bible_words():
    esv = "You are not able to go against this Philistine to fight with him, for you are but a youth"
    assert quoted(esv, "And Saul said to David, “You are not able to go against this Philistine to fight with him, "
                       "for you are but a youth.” Friends, listen.")  # fmt: skip
    assert not quoted(esv, "Saul told David he cannot fight this Philistine because he is young.")


def seg(i: int, text: str) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=i * 3.0, end_s=i * 3.0 + 2, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


async def test_the_translator_is_told_to_use_the_bible_text_and_is_checked():
    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    fake = FakeTranslator()  # echoes the Russian: never the English Bible text → re-translated once, then flagged
    bible = EnglishBible("esv")  # ESV is not imported in tests: the bundled KJV
    svc = RuEnTranslationService(fake, TranslationSettings(), emit, bible)
    svc.start()
    g = RuThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for i, text in enumerate(["Первая книга Царств, 17 глава, 33 стих.", READ[33] + "."]):
        for t in g.add(seg(i, text)):
            await svc.submit(t)
    await svc.drain()
    t = out[1]
    kjv = bible.verses("1SA", 17, 33, 33)[0].text
    prompt = next(m for m in fake.calls if READ[33][:30] in m[-1]["content"])[-1]["content"]
    assert "READING ALOUD" in prompt and kjv in prompt and "1 Samuel 17:33" in prompt
    assert any(s.read_aloud and s.en_ref == "1 Samuel 17:33" for s in t.scripture)
    assert t.verification["retried"] is True  # asked again with the exact Bible wording
    retry = fake.calls[-1][-1]["content"]
    assert "1 Samuel 17:33 aloud" in retry and kjv in retry
    assert not any(s.read_aloud for s in out[0].scripture)  # only announced, not read: nothing to quote


async def test_english_to_russian_reads_the_synodal_text_when_the_pastor_reads_a_verse():
    """Owner 2026-11-18: "…and if we translate to Russian then RST"."""
    from churchtranslate.translation.service import ThoughtGrouper, TranslationService  # noqa: PLC0415

    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    fake = FakeTranslator()
    svc = TranslationService(fake, TranslationSettings(), emit)
    svc.start()
    g = ThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    spoken = ["Turn with me to John chapter 3, verse 16.",
              "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him "
              "should not perish, but have everlasting life."]  # fmt: skip
    for i, text in enumerate(spoken):
        for t in g.add(seg(i, text)):
            await svc.submit(t)
    await svc.drain()
    rst = SynodalBible().verse("JHN", 3, 16).text  # type: ignore[union-attr]
    prompt = next(m for m in fake.calls if "whosoever" in m[-1]["content"])[-1]["content"]
    assert "READING ALOUD" in prompt and rst in prompt
    assert any(s.read_aloud for s in out[1].scripture)
    assert "aloud" in fake.calls[-1][-1]["content"]  # not quoted by the fake → asked again with the Synodal text
    assert not any(s.read_aloud for s in out[0].scripture)  # announced only


def test_translator_rules_for_this_sermons_mistakes():
    """Owner 2026-11-18 (recommendation 6), real mistakes of YouTube ru-sermon-A."""
    from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN  # noqa: PLC0415
    from churchtranslate.translation.ru_en_verify import check_ru_en  # noqa: PLC0415

    for must in ("1 Samuel 17, never \"First Kings\"", "-> Hebron", "-> Absalom", "-> Bathsheba", "-> Nathan",
                 "[brackets]", "«как ни …»", "never replaced by a guess"):  # fmt: skip
        assert must in SYSTEM_RULES_RU_EN
    ru = "люди не употребляют в ругании а имя Иисуса Христа часто повторяют"
    flags = check_ru_en(ru, "People do not use [other gods'] names in swearing, but the name of Jesus Christ is often "
                            "repeated.")  # fmt: skip
    assert any(f.code == "bracket_added" and f.severity == "high" for f in flags)
    plain = "People do not use names in swearing, but the name of Jesus Christ is often repeated."
    assert not any(f.code == "bracket_added" for f in check_ru_en(ru, plain))


def test_everyday_spelling_of_james_is_found_but_not_the_name_alone():
    """YouTube ru-sermon-D 2026-11-18: «Яков, 1 глава, 12 стих» (Synodal: «Иакова») was missed."""
    assert [(r.book, r.chapter, r.verse_start) for r in find_references_ru("Яков, 1 глава, 12 стих.")] == [
        ("JAS", 1, 12)
    ]
    assert find_references_ru("Яков возвращает нас к тому, с чего начал свое послание.") == []
    assert find_references_ru("Яков 12 лет работал") == []
