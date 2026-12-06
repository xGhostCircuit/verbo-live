"""Wrong meanings of the live service 2026-11-29 (TEST FIXTURES: no audio, no real AI; sentences from that service)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

from churchtranslate.contracts import ThoughtTranslation
from churchtranslate.paid import chain as chain_mod
from churchtranslate.paid.claude import CHOOSE_RULE, EN_RU_RULES, ClaudeTranslator
from churchtranslate.paid.cloud_hearing import VOICE_RMS, CloudHearing
from churchtranslate.paid.second_hearing import marked, second_hearing
from churchtranslate.paid.usage import Usage
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.checks import check_translation
from churchtranslate.translation.prompt import build_messages
from churchtranslate.translation.providers import Completion
from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN
from churchtranslate.translation.service import TranslationService

GOD = "And as God came up behind me, I mean several people come along,"


def spoken(text: str, start: float = 0.0, step: float = 0.35) -> list[tuple[str, float, float]]:
    return [(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]


# ------------------------------------------------------------------------------------------------ second hearing
def test_god_for_this_guy_is_marked():
    words = spoken("and this guy came up behind me. I mean several people come along. hey man")
    assert second_hearing(GOD, 0.0, 5.0, words) == (
        "And {as God / this guy} came up behind me, I mean several people come along,"
    )


def test_agreement_and_harmless_differences_are_not_marked():
    assert second_hearing(GOD, 0.0, 5.0, spoken(GOD)) is None
    text = "He says we need to be careful with the gospel and then everyday living."
    other = "He says we need to be careful with the gospel in everyday living."
    assert second_hearing(text, 0.0, 5.0, spoken(other)) is None


def test_a_lost_negation_is_marked():
    text = "He says there Let there be any fornicator among you all."
    other = "He says there lest there be any fornicator among you all."
    assert "{Let / lest}" in (second_hearing(text, 0.0, 5.0, spoken(other)) or "")


def test_nothing_is_marked_without_enough_local_words_or_when_it_heard_something_else():
    assert second_hearing(GOD, 0.0, 5.0, []) is None
    assert second_hearing(GOD, 0.0, 5.0, spoken("God is great and we sing this song again and again today")) is None


def test_the_words_of_the_piece_before_never_slip_in():
    words = spoken("thank you Lord. And we look back over our year again today", step=0.4)
    before = ("thank you Lord.", 0.0)
    assert second_hearing("As we look back over our year again today", 1.2, 5.0, words, before) is None


# ------------------------------------------------------------------------------------------------ Claude
class FakeClaude:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        text = json.dumps({"english": "x", "translation": "Перевод."})
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0,
                                  cache_creation_input_tokens=0))  # fmt: skip


async def test_claude_chooses_only_where_marked_and_only_the_translation_is_spoken(tmp_path):
    fake = FakeClaude()
    c = ClaudeTranslator("k", Usage(tmp_path / "u.json"), client=fake)
    mark = "And {as God / this guy} came up behind me"
    assert marked(mark) and (await c.complete(build_messages(GOD, [], heard_too=mark))).text == "Перевод."
    await c.complete(build_messages(GOD, []))
    await c.complete([{"role": "system", "content": SYSTEM_RULES_RU_EN}, {"role": "user", "content": mark}])
    props = [list(k["output_config"]["format"]["schema"]["properties"]) for k in fake.calls]
    assert props == [["english", "translation"], ["translation"], ["translation"]]
    assert [CHOOSE_RULE in k["messages"][-1]["content"] for k in fake.calls] == [True, False, False]
    assert [EN_RU_RULES in k["system"][0]["text"] for k in fake.calls] == [True, True, False]


class Says:
    """Fake translator: answers in order."""

    model = "fake"

    def __init__(self, *answers: str) -> None:
        self.answers, self.calls = list(answers), []

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        self.calls.append(messages)
        t = self.answers.pop(0)
        return Completion(text=t, raw=t, first_token_ms=None, total_ms=1.0, generation_tokens=1, generation_tps=None,
                          peak_memory_gb=None, finish_reason="stop")  # fmt: skip


async def translate(tr: Says, en: str, second: Any) -> ThoughtTranslation:
    out: list[ThoughtTranslation] = []

    async def emit(t: ThoughtTranslation) -> None:
        out.append(t)

    svc = TranslationService(tr, TranslationSettings(), emit, review=False)  # type: ignore[arg-type]
    svc.second_hearing = second
    svc.start()
    await svc.submit(ThoughtTranslation(session_id="s", sequence=1, source_segment_ids=[], start_s=0, end_s=5,
                                        en_text=en))  # fmt: skip
    await svc.drain(5)
    return out[-1]


async def test_the_marks_are_never_spoken_and_the_source_text_is_kept():
    tr = Says("И {Бог / этот парень} подошёл ко мне сзади, несколько человек.", "И он подошёл ко мне сзади.")
    t = await translate(tr, GOD, lambda _t: "And {as God / this guy} came up behind me")
    assert "{" not in (t.ru_text or "") and t.en_text == GOD
    assert "{as God" in tr.calls[0][-1]["content"] and "{as God" not in tr.calls[1][-1]["content"]


async def test_a_broken_second_hearing_never_blocks_the_translation():
    def broken(_t: Any) -> str:
        raise RuntimeError("x")

    assert (await translate(Says("Бог есть любовь."), "God is love.", broken)).ru_text == "Бог есть любовь."


def test_english_left_inside_the_russian_is_retried_but_a_quoted_word_is_not():
    codes = {f.code for f in check_translation("to remove every obstacle", "Это значит устранить every препятствие.")}
    assert "english_left" in codes
    codes = {f.code for f in check_translation("a profane person", "человек мирской, то есть profane.")}
    assert "english_left" not in codes


# ------------------------------------------------------------------------------------------------ cuts and joining
def test_the_voice_line_rises_only_in_a_loud_noisy_room(tmp_path):
    async def nothing(*_a: object) -> None:
        return None

    def line(noisy: bool, quiet: float, loud: float) -> float:
        h = CloudHearing("k", "en", [], lambda: 0.0, nothing, Usage(tmp_path / "u.json"), lambda: 5.0, nothing,
                         noisy_room=noisy)  # fmt: skip
        h._levels.extend(quiet if k % 3 == 0 else loud for k in range(60))  # noqa: SLF001
        return h._voice_rms()  # noqa: SLF001

    assert line(False, 0.008, 0.2) <= VOICE_RMS  # Russian: unchanged
    assert line(True, 0.008, 0.2) > 0.02  # today's mixer: the hum between sentences is under the line
    assert line(True, 0.0004, 0.0057) <= VOICE_RMS  # a quiet pastor: unchanged
    assert line(True, 0.008, 0.02) <= VOICE_RMS  # little distance to the speaker: never above him


async def test_english_pieces_are_joined_and_an_unfinished_one_goes_after_silence(tmp_path, monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")
    monkeypatch.setattr(chain_mod, "IDLE_FLUSH_S", 0.0)
    from churchtranslate.settings.schema import AppSettings  # noqa: PLC0415

    s = AppSettings()
    s.paid_ai.engine = "cloud_chain"
    sm: Any = SimpleNamespace(
        settings=SimpleNamespace(settings=s), bus=SimpleNamespace(publish=lambda *a: None), speech=None,
        retiring=None, _audio_now=lambda: 10.0, session={"session_id": "s"}, grouper=SimpleNamespace(sequence=0),
        translation=SimpleNamespace(bible=None), store=SimpleNamespace(upsert_translation=lambda t: None),
        transcriber=None)  # fmt: skip
    c = chain_mod.CloudChain(sm, Usage(tmp_path / "u.json"), "k" * 20, "k" * 20, claude_client=FakeClaude())
    assert c.hearing.noisy_room and c.hearing.long_piece_s == chain_mod.LONG_PIECE_S
    got: list[str] = []

    async def submit(t: ThoughtTranslation) -> None:
        got.append(t.en_text)

    c.service.submit = submit  # type: ignore[method-assign]
    await c._heard(0.0, 2.0, "there is so much of God")  # noqa: SLF001
    await c._heard(2.0, 4.0, "that we may miss.")  # noqa: SLF001
    assert got == ["there is so much of God that we may miss."]
    await c._heard(4.0, 5.0, "And then we")  # noqa: SLF001
    await asyncio.sleep(0.5)
    assert got[1:] == ["And then we"]  # nothing is lost when he stops inside a sentence
    last = ThoughtTranslation(session_id="s", sequence=9, source_segment_ids=[], start_s=0, end_s=1, en_text=GOD)
    assert c._second_hearing(last) is None  # noqa: SLF001 - paid AI only: no local recognizer
