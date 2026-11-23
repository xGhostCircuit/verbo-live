"""Russian → English reviewer checks: false alarms seen live (2026-11-18) and which findings are retried."""

from __future__ import annotations

import pytest

from churchtranslate.translation.ru_en_verify import check_ru_en


@pytest.mark.parametrize(
    ("ru", "en"),
    [  # false "negation added" alarms seen live 2026-11-18
        ("Но когда мы говорим о Боге, надо говорить не только о любви, но и о милости.",
         "But when we speak about God, we must speak not only about love, but also about mercy."),
        ("There's nothing good about bad news.", "There is nothing good about bad news."),  # English passed through
        ("Ибо незнавшего греха Он сделал для нас жертвою за грех.",
         "For our sake he made him to be sin who knew no sin."),
    ],
)  # fmt: skip
def test_no_false_negation_alarms(ru, en):
    assert "negation_added" not in [f.code for f in check_ru_en(ru, en)]


def test_a_real_added_negation_is_still_flagged():
    assert "negation_added" in [f.code for f in check_ru_en("Он пришел домой.", "He did not come home.")]


def test_only_dangerous_meaning_changes_are_retried():
    from churchtranslate.translation.checks import Flag  # noqa: PLC0415
    from churchtranslate.translation.ru_en import dangerous_meaning_change  # noqa: PLC0415

    real = [  # reviewer messages of 2026-11-18
        "Translation reverses 'has sin' to 'has no sin', contradicting the source.",
        "Translation confuses 'gave up' with 'destroyed', contradicting the source.",
        "Wrong book: James 1:13 became 1 Chronicles 13.",
    ]
    minor = ["The English is awkward and loses the emphasis.", "Slightly different nuance of 'attitude'."]
    assert all(dangerous_meaning_change(Flag("verifier_meaning_changed", m, "high")) for m in real)
    assert not any(dangerous_meaning_change(Flag("verifier_meaning_changed", m, "high")) for m in minor)
    assert not dangerous_meaning_change(Flag("verifier_omission", real[0], "high"))  # handled by its own rule


def test_the_translator_is_told_which_part_of_a_verse_he_skipped():
    """Real model 2026-11-19: he read only the second half of John 3:36 and the ESV's first half was added."""
    from churchtranslate.bible.english import EnglishBible  # noqa: PLC0415
    from churchtranslate.contracts import ThoughtTranslation  # noqa: PLC0415
    from churchtranslate.settings.schema import TranslationSettings  # noqa: PLC0415
    from churchtranslate.translation.ru_en import RuEnTranslationService  # noqa: PLC0415

    async def emit(_t):
        pass

    svc = RuEnTranslationService(None, TranslationSettings(), emit, EnglishBible("kjv"))

    def block(ru: str) -> str:
        t = ThoughtTranslation(session_id="s", thought_id="x", sequence=0, source_segment_ids=[], en_text=ru,
                               start_s=0, end_s=1)  # fmt: skip
        return svc._scripture_ru_en(t)  # noqa: SLF001 - the prompt text is what this test checks

    half = block("Не верующий в Сына не увидит жизни, но гнев Божий пребывает в нем.")
    assert "John 3:36" in half and "does NOT read these words of it" in half and "«Верующий в Сына имеет жизнь" in half
    whole = block(
        "Потому что плотские помышления суть вражда против Бога, ибо закону Божьему не покоряется, да и не могут."
    )
    assert "Romans 8:7" in whole and "does NOT read" not in whole


def test_a_misheard_book_is_corrected_from_the_verse_he_reads():
    """Live 2026-11-18: «Исход, Иоаннам, 5 -6. никто, да не обольщает вас…» (Ephesians 5:6) was spoken "Exodus, John,
    5-6"; the general rule was ignored by the model. Owner 2026-11-19: the Russian stays as heard, the translator is
    told the real reference — only when the verse is read in full AND its own numbers were said."""
    from churchtranslate.bible.english import EnglishBible  # noqa: PLC0415
    from churchtranslate.contracts import ThoughtTranslation  # noqa: PLC0415
    from churchtranslate.settings.schema import TranslationSettings  # noqa: PLC0415
    from churchtranslate.translation.ru_en import RuEnTranslationService, misheard_reference  # noqa: PLC0415

    async def emit(_t):
        pass

    svc = RuEnTranslationService(None, TranslationSettings(), emit, EnglishBible("kjv"))
    ru = ("Исход, Иоаннам, 5 -6. никто, да не обольщает вас пустыми словами, ибо за это приходит гнев Божий на сынов "
          "противления».")  # fmt: skip
    t = ThoughtTranslation(session_id="s", thought_id="x", sequence=0, source_segment_ids=[], en_text=ru,
                           start_s=0, end_s=1)  # fmt: skip
    block = svc._scripture_ru_en(t)  # noqa: SLF001 - the prompt text is what this test checks
    assert (
        "MISHEARD its reference as «Исход, Иоаннам, 5 -6»" in block
        and 'write the reference as "Ephesians 5:6"' in block
    )
    assert t.en_text == ru  # the Russian source is never changed
    # real model 2026-11-19: notes were ignored; the translator is given the reference of the verse he reads
    assert svc._marked_source(ru).startswith("Ефесянам 5:6. никто, да не обольщает")  # noqa: SLF001
    assert misheard_reference(ru, 5, 7) is None  # other numbers: no correction
    assert misheard_reference("Никто да не обольщает вас пустыми словами", 5, 6) is None  # no numbers said


def test_the_unread_end_of_a_verse_inside_a_clause_is_named_and_the_bible_words_replace_his():
    """Live 2026-11-22 (Acts 20:20): he read up to «…и чему не учил бы вас» and «всенародно и по домам» only in the next
    piece; the whole ESV verse was given (said twice), and 7 of 10 answers added a second translation after it."""
    from churchtranslate.bible.english import EnglishBible  # noqa: PLC0415
    from churchtranslate.bible.read_aloud import unread_edges  # noqa: PLC0415
    from churchtranslate.contracts import ThoughtTranslation  # noqa: PLC0415
    from churchtranslate.settings.schema import TranslationSettings  # noqa: PLC0415
    from churchtranslate.translation.ru_en import RuEnTranslationService  # noqa: PLC0415

    v = "как я не пропустил ничего полезного, о чем вам не проповедывал бы и чему не учил бы вас всенародно и по домам,"
    said = "В этой книге как я не пропустил ничего полезного, о чём вам не проповедовал бы и чему не учил бы вас."
    assert unread_edges(v, said) == ("", "всенародно и по домам")
    assert unread_edges(v, v) == ("", "") and unread_edges(v, "совсем другое") == ("", "")

    async def emit(_t):
        pass

    svc = RuEnTranslationService(None, TranslationSettings(), emit, EnglishBible("kjv"))
    t = ThoughtTranslation(session_id="s", thought_id="x", sequence=0, source_segment_ids=[], en_text=said, start_s=0,
                           end_s=1)  # fmt: skip
    block = svc._scripture_ru_en(t)  # noqa: SLF001 - the prompt text is what this test checks
    assert "Acts 20:20" in block and "«всенародно и по домам»" in block and "REPLACE" in block
    assert 'house,"' not in block  # the verse's last comma is not given (it invited a continuation)
