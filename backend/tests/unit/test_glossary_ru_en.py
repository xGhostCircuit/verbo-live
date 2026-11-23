"""Russian → English glossary (step RE5). Translator = TEST FIXTURE (FakeTranslator), not a real model.
Sentences marked "real" are from the recognized Russian sermon (ru-sermon-T, data/eval/ru_en_re1)."""

from __future__ import annotations

import pytest

from churchtranslate.contracts import FinalTranscriptSegment, TranslationStatus
from churchtranslate.glossary.ru_en import (
    RuEnGlossaryStore,
    RuEnTerm,
    glossary_block_ru_en,
    relevant_terms_ru,
    ru_en_store,
)
from churchtranslate.glossary.store import GlossaryError, glossary_store
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.ru_en import RuEnTranslationService, RuThoughtGrouper
from tests.conftest import FakeTranslator

OWNER_TERMS = {  # owner prompt §19, exactly
    "Благодать": "grace", "Спасение": "salvation", "Покаяние": "repentance", "Оправдание": "justification",
    "Освящение": "sanctification", "Святой Дух": "the Holy Spirit", "Завет": "covenant",
    "Воскресение": "resurrection", "Искупление": "redemption", "Вера": "faith", "Милость": "mercy",
    "Праведность": "righteousness", "Царство Божие": "the kingdom of God", "Вечная жизнь": "eternal life",
}  # fmt: skip


def test_starter_has_the_owners_terms_and_is_separate_from_english_to_russian():
    v, terms = ru_en_store().current()
    by_ru = {t.ru: t for t in terms}
    assert v == 1 and len(terms) == 71  # 58 + 13 church words from the live service of 2026-11-18
    assert {k: by_ru[k].en for k in OWNER_TERMS} == OWNER_TERMS
    assert by_ru["Голгофский крест"].en == "the cross at Calvary" and by_ru["Копейка"].en == "penny"
    assert ru_en_store().db_path.name == "glossary_ru_en.sqlite" != glossary_store().db_path.name
    en_before = glossary_store().current()
    ru_en_store().add(RuEnTerm("church test", "Тестовый термин"))
    assert glossary_store().current() == en_before  # English → Russian glossary untouched


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("по благодати Божьей", ["Благодать"]),
        ("исполнены Святым Духом", ["Святой Дух"]),
        ("ищите прежде Царствия Божьего", ["Царство Божие"]),  # the phrase, not «Царство» inside it
        ("верой и правдой", ["Вера"]),
        ("это верно сказано", []),  # «верно» = "correct", not faith
        ("грешник", []),
        ("Ветхий Завет и Новый Завет", ["Ветхий Завет", "Новый Завет"]),
        ("в истории искупления, знаете", ["Искупление"]),  # real
        ("вечере Господней", ["Вечеря Господня"]),  # real (RE3: once translated "Lord's evenings")
    ],
)
def test_russian_forms_match_and_look_alikes_do_not(text, expected):
    found = [t.ru for t in relevant_terms_ru(text, ru_en_store().current()[1])]
    assert sorted(found) == sorted(expected)


def test_terms_are_checked_and_unique_by_the_russian_term():
    s = ru_en_store()
    with pytest.raises(GlossaryError, match="Russian letters"):
        s.add(RuEnTerm("grace", "grace"))
    with pytest.raises(GlossaryError, match="English letters"):
        s.add(RuEnTerm("благодать", "благодать"))
    with pytest.raises(GlossaryError, match="already in the glossary"):
        s.add(RuEnTerm("favor", "БЛАГОДАТЬ"))
    with pytest.raises(GlossaryError, match="Say when"):
        s.add(RuEnTerm("vine", "Лоза", alternatives=[{"en": "grapevine", "when": ""}]))


def test_history_restore_and_csv_round_trip(tmp_path):
    s = RuEnGlossaryStore(tmp_path / "g.sqlite")
    v1, terms = s.current()
    t = next(x for x in terms if x.ru == "Прообраз")
    s.update(t.id, RuEnTerm("foreshadowing", "Прообраз", "theology", "", [], t.id))
    assert [h.action for h in s.history()][:2] == ["edit", "seed"]
    assert "«Прообраз» = type → «Прообраз» = foreshadowing" in s.history()[0].summary
    csv_text = s.export_csv()
    assert csv_text.splitlines()[0] == "ru,en,category,notes,alternatives"
    assert "favor (kindness between people, not God's grace)" in csv_text
    s.restore(v1)
    assert next(x for x in s.current()[1] if x.ru == "Прообраз").en == "type"
    r = s.import_csv("ru,en,alternatives\nПрообраз,type,figure (a picture in Scripture)\nЛоза,the vine,\n")
    assert (r["added"], r["updated"]) == (1, 1)
    assert next(x for x in s.current()[1] if x.ru == "Прообраз").alternatives == [
        {"en": "figure", "when": "a picture in Scripture"}
    ]
    with pytest.raises(GlossaryError, match="Nothing was imported"):
        s.import_csv("ru,en\nбез перевода,\n")


def test_prompt_block_lists_preferences_not_forced_substitutions():
    terms = relevant_terms_ru("Милость Божья", ru_en_store().current()[1])
    block = glossary_block_ru_en(terms)
    assert "«Милость» = mercy; or grace (when the pastor clearly means unearned favor)" in block
    assert "the pastor's meaning comes first" in block


def seg(i: int, text: str) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=i * 3.0, end_s=i * 3.0 + 2, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


async def test_translator_and_reviewer_get_the_church_terms():
    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    fake = FakeTranslator()
    svc = RuEnTranslationService(fake, TranslationSettings(verification_mode="maximum"), emit)
    svc.start()
    g = RuThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for t in g.add(seg(0, "Адам — прообраз Христа, и это не просто благодать.")):  # real terms
        await svc.submit(t)
    await svc.drain()
    assert out[0].status == TranslationStatus.TRANSLATED
    translate = next(m for m in fake.calls if "interpreter" in m[0]["content"])[1]["content"]
    review = next(m for m in fake.calls if "strict reviewer of Russian-to-English" in m[0]["content"])[1]["content"]
    for prompt in (translate, review):
        assert "«Прообраз» = type" in prompt and "«Благодать» = grace" in prompt
