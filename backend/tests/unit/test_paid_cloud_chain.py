"""Paid option B (cloud hearing + Claude with our glossary/Bible + our voices) and its local-AI backup.

TEST FIXTURE: a fake OpenAI transcription server on localhost and a fake Claude client. No audio goes to OpenAI,
nothing is sent to Anthropic, nothing is charged; nothing here is a measurement of the real services (rule 4).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import websockets

from churchtranslate.contracts import ThoughtTranslation, TranslationStatus
from churchtranslate.paid import chain as chain_mod
from churchtranslate.paid import keys
from churchtranslate.paid.bridge import PaidBridge
from churchtranslate.paid.chain import CloudChain, split_joined
from churchtranslate.paid.claude import ClaudeTranslator
from churchtranslate.paid.cloud_hearing import CloudHearing
from churchtranslate.paid.usage import Usage
from churchtranslate.settings.schema import AppSettings
from churchtranslate.translation.prompt import SYSTEM_RULES

KEY = "sk-test-" + "x" * 40


@pytest.fixture(autouse=True)
def file_secrets(monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")  # never the real Keychain in tests
    monkeypatch.setattr(chain_mod, "church_keywords", lambda _d="en-ru": ["fatherless", "Exodus"])


# ---------------------------------------------------------------------------------------------------- Claude
class FakeClaude:
    """Answers like the Anthropic Messages API (structured output)."""

    def __init__(self, answers: list[str] | None = None, fail: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.answers = answers or []
        self.fail = fail
        self.messages = self

    async def create(self, **kw: Any) -> Any:
        import anthropic  # noqa: PLC0415

        self.calls.append(kw)
        if self.fail:
            raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]
        text = self.answers.pop(0) if self.answers else json.dumps({"translation": "Перевод."})
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=1000,
                                  cache_creation_input_tokens=0))  # fmt: skip

    async def close(self) -> None:
        return None


async def test_claude_translates_as_json_only_so_notes_are_never_spoken(tmp_path):
    fake = FakeClaude([json.dumps({"translation": "Бог есть любовь."}), "Wait, the source is unclear …",
                       "plain review answer"])  # fmt: skip
    usage = Usage(tmp_path / "u.json")
    c = ClaudeTranslator(KEY, usage, client=fake)
    msgs = [{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": "God is love."}]
    r = await c.complete(msgs)
    assert r.text == "Бог есть любовь."
    kw = fake.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["output_config"]["format"]["type"] == "json_schema"
    assert "Never add notes" in kw["system"][0]["text"] and kw["system"][0]["cache_control"]
    assert (await c.complete(msgs)).text == ""  # not JSON: never spoken (the service retries, then reports it)
    review = await c.complete([{"role": "system", "content": "Review rules"}, {"role": "user", "content": "x"}])
    assert review.text == "plain review answer" and "format" not in fake.calls[2]["output_config"]
    assert usage.this_month_usd() > 0 and c.calls == 3


# ---------------------------------------------------------------------------------------------------- hearing
class FakeTranscribe:
    """Answers like gpt-live-transcribe: session.updated; for each commit, committed + completed ("piece N")."""

    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = []
        self.received_s = 0.0
        self.commits = 0
        self.drop_after_commits: int | None = None
        self.server: Any = None

    async def handler(self, ws: Any) -> None:
        async for msg in ws:
            e = json.loads(msg)
            if e["type"] == "session.update":
                self.sessions.append(e["session"])
                await ws.send(json.dumps({"type": "session.updated", "session": {}}))
            elif e["type"] == "input_audio_buffer.append":
                import base64  # noqa: PLC0415

                self.received_s += len(base64.b64decode(e["audio"])) / 2 / 24000
            elif e["type"] == "input_audio_buffer.commit":
                self.commits += 1
                if self.drop_after_commits and self.commits >= self.drop_after_commits:
                    await ws.close()
                    return
                item = f"item{self.commits}"
                await ws.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))
                await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                          "item_id": item, "transcript": f"piece {self.commits}"}))  # fmt: skip

    async def __aenter__(self) -> FakeTranscribe:
        self.server = await websockets.serve(self.handler, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *a: object) -> None:
        self.server.close()
        await self.server.wait_closed()

    def connect(self, _url: str, key: str) -> Any:
        return websockets.connect(f"ws://127.0.0.1:{self.port}", additional_headers={"Authorization": f"Bearer {key}"},
                                  open_timeout=3)  # fmt: skip


def speech(seconds: float, loud: bool = True) -> np.ndarray:
    n = int(seconds * 16000)
    return (np.sin(np.arange(n) / 5) * 0.3).astype(np.float32) if loud else np.zeros(n, np.float32)


async def stream(h: CloudHearing, audio: np.ndarray, clock: list[float]) -> None:
    for i in range(0, len(audio), 1600):  # 100 ms blocks, real time
        clock[0] += 0.1
        h.feed(audio[i : i + 1600])
        await asyncio.sleep(0.1)


async def test_hearing_cuts_at_pauses_and_returns_pieces_in_order_with_the_church_words(tmp_path):
    clock = [0.0]
    heard: list[tuple[float, float, str]] = []
    states: list[str] = []

    async def on_text(s: float, e: float, t: str) -> None:
        heard.append((s, e, t))

    async def on_state(s: str) -> None:
        states.append(s)

    async with FakeTranscribe() as fake:
        h = CloudHearing(KEY, "en", ["fatherless", "bad<word"], lambda: clock[0], on_text, Usage(tmp_path / "u.json"),
                         lambda: 5.0, on_state, tmp_path / "log.jsonl", connect=fake.connect,
                         max_turn_s=3.0)  # fmt: skip
        h.start()
        while h.status.state != "live":
            await asyncio.sleep(0.05)
        audio = np.concatenate([speech(2.0), speech(0.8, loud=False), speech(4.0), speech(0.8, loud=False)])
        await stream(h, audio, clock)
        await h.stop()
    tr = fake.sessions[0]["audio"]["input"]["transcription"]
    assert tr["model"] == "gpt-live-transcribe" and tr["languages"] == ["en"]
    assert tr["keywords"] == ["fatherless"]  # a word OpenAI would refuse is left out, not the whole session
    assert fake.sessions[0]["audio"]["input"]["turn_detection"] is None
    texts = [t for _, _, t in heard]
    assert texts == [f"piece {i}" for i in range(1, len(texts) + 1)] and len(texts) >= 3  # pause + the 3 s cap
    assert all(s < e for s, e, _ in heard) and heard[0][0] < 0.3
    assert states[:2] == ["connecting", "live"] and states[-1] == "stopped"


async def test_hearing_finds_the_pauses_of_a_quiet_pastor(tmp_path):
    """Live 2026-11-22 (partner church): the pastor at about -45 dBFS was under the fixed -40 dB voice line; no pause was
    seen and pieces were cut every 8 s mid-word. The voice line now follows the room's own quiet level."""
    clock = [0.0]
    heard: list[tuple[float, float, str]] = []

    async def on_text(s: float, e: float, t: str) -> None:
        heard.append((s, e, t))

    async def on_state(_s: str) -> None:
        pass

    def quiet_speech(seconds: float) -> np.ndarray:
        n = int(seconds * 16000)
        return (np.sin(np.arange(n) / 5) * 0.008).astype(np.float32)  # rms ~0.0057 = -45 dBFS

    def room(seconds: float) -> np.ndarray:
        rng = np.random.default_rng(1)
        return (rng.standard_normal(int(seconds * 16000)) * 0.0004).astype(np.float32)  # -68 dBFS

    async with FakeTranscribe() as fake:
        # default 8 s cap
        h = CloudHearing(KEY, "ru", [], lambda: clock[0], on_text, Usage(tmp_path / "u.json"), lambda: 5.0, on_state,
                         tmp_path / "log.jsonl", connect=fake.connect)  # fmt: skip
        h.start()
        while h.status.state != "live":
            await asyncio.sleep(0.05)
        audio = np.concatenate([room(1.0), quiet_speech(2.0), room(0.8), quiet_speech(2.0), room(0.8)])
        await stream(h, audio, clock)
        assert fake.commits >= 2  # both phrases ended at their pauses (before: one 8 s cut, nothing at the pauses)
        await h.stop()


async def test_hearing_keeps_the_start_of_the_service_while_the_first_connection_opens(tmp_path):
    """Live 2026-11-19 (B, 9SV): the first sentence was said by both voices (B connected after it began)."""
    clock = [0.0]
    heard: list[tuple[float, float, str]] = []

    async def on_text(s: float, e: float, t: str) -> None:
        heard.append((s, e, t))

    async def on_state(_s: str) -> None:
        return None

    async with FakeTranscribe() as fake:
        fast = fake.connect

        async def slow(url: str, key: str) -> Any:
            await asyncio.sleep(1.2)  # the pastor already speaks while OpenAI connects
            return await fast(url, key)

        h = CloudHearing(KEY, "en", [], lambda: clock[0], on_text, Usage(tmp_path / "u.json"), lambda: 5.0,
                         on_state, connect=slow, max_turn_s=3.0)  # fmt: skip
        h.start()
        await stream(h, np.concatenate([speech(3.0), speech(0.8, loud=False)]), clock)
        await h.stop()
    assert 3.4 <= fake.received_s <= 4.2  # the first 1.2 s were sent too, once
    assert heard and heard[0][0] < 0.3  # B's first piece starts at the start of the service


async def test_hearing_lost_goes_offline_then_comes_back(tmp_path, monkeypatch):
    from churchtranslate.paid import cloud_hearing  # noqa: PLC0415

    monkeypatch.setattr(cloud_hearing, "RETRY_S", [0.2])
    clock = [0.0]
    states: list[str] = []

    async def on_text(*_a: object) -> None:
        return None

    async def on_state(s: str) -> None:
        states.append(s)

    async with FakeTranscribe() as fake:
        fake.drop_after_commits = 1
        h = CloudHearing(KEY, "en", [], lambda: clock[0], on_text, Usage(tmp_path / "u.json"), lambda: 5.0, on_state,
                         connect=fake.connect, max_turn_s=1.5)  # fmt: skip
        h.start()
        await stream(h, speech(2.5), clock)
        fake.drop_after_commits = None
        await stream(h, speech(2.0), clock)
        await h.stop()
    assert "offline" in states and states.count("live") >= 2 and h.status.reconnects >= 1


# ---------------------------------------------------------------------------------------------------- the chain
def fake_manager(now: list[float]) -> Any:
    published: list[ThoughtTranslation] = []
    stored: list[ThoughtTranslation] = []
    s = AppSettings()
    s.paid_ai.engine, s.paid_ai.monthly_limit_usd = "cloud_chain", 5.0

    async def publish(t: ThoughtTranslation) -> None:
        published.append(t)

    return SimpleNamespace(settings=SimpleNamespace(settings=s), bus=SimpleNamespace(publish=lambda *a: None),
                           speech=None, retiring=None, _audio_now=lambda: now[0], session={"session_id": "s"},
                           _publish_translation=publish, published=published, grouper=SimpleNamespace(sequence=10),
                           translation=SimpleNamespace(bible=None), stored=stored,
                           store=SimpleNamespace(upsert_translation=stored.append))  # fmt: skip


def local(seq: int, start: float, end: float) -> ThoughtTranslation:
    return ThoughtTranslation(session_id="s", sequence=seq, source_segment_ids=[], start_s=start, end_s=end,
                              en_text=f"English {seq}", ru_text=f"Русский {seq}",
                              status=TranslationStatus.TRANSLATED)  # fmt: skip


def cloud(seq: int, start: float, end: float, status: TranslationStatus = TranslationStatus.TRANSLATED) -> Any:
    t = local(seq, start, end)
    t.status, t.release = status, {"engine": "cloud-chain"}
    return t


async def test_b_speaks_with_our_voice_and_the_local_ai_covers_exactly_what_b_did_not_deliver(tmp_path):
    now = [10.0]
    sm = fake_manager(now)
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    assert not c.covers(local(1, 2.0, 8.0))  # before B was live: the local voice speaks it
    await c._on_hearing("live")  # noqa: SLF001
    assert c.live and c.live_from_s == 10.0
    assert c.covers(local(2, 11.0, 15.0)) and c.covers(local(3, 15.0, 20.0))
    await c._emit(cloud(20, 11.0, 15.0))  # noqa: SLF001 - B delivered the sentence ending at 15 s
    assert [t.sequence for t in sm.published] == [20] and c.delivered_until_s == 15.0
    now[0] = 22.0
    await c._on_hearing("offline")  # noqa: SLF001 - internet lost
    assert [t.sequence for t in sm.published] == [20, 3]  # 2 was delivered by B; 3 was not: the local voice says it
    await c._emit(cloud(21, 15.0, 20.0))  # noqa: SLF001 - B's late answer for that stretch: kept, not spoken twice
    assert [t.sequence for t in sm.published] == [20, 3] and sm.stored[-1].sequence == 21
    assert not c.covers(local(4, 20.0, 25.0))


async def test_claude_failing_hands_over_and_its_return_switches_back_at_once(tmp_path):
    now = [10.0]
    sm = fake_manager(now)
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    await c._on_hearing("live")  # noqa: SLF001
    c.covers(local(2, 11.0, 15.0))
    now[0] = 18.0
    await c._emit(cloud(20, 11.0, 15.0, TranslationStatus.FAILED))  # noqa: SLF001
    assert not c.live and c.state() == "offline" and [t.sequence for t in sm.published] == [2]
    now[0] = 30.0
    await c._emit(cloud(21, 16.0, 20.0))  # noqa: SLF001 - Claude answers again
    assert c.live and c.live_from_s == 30.0 and [t.sequence for t in sm.published] == [2]  # 21: local spoke it


def test_option_b_needs_both_keys_and_english_to_russian(tmp_path):
    sm = fake_manager([0.0])
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    assert "does not support" in (b.can_start("en-de", True, True) or "")
    assert "OpenAI API key" in (b.can_start("en-ru", True, True) or "")
    keys.save("openai", KEY)
    assert "Claude API key" in (b.can_start("en-ru", True, True) or "")
    keys.save("anthropic", KEY)
    assert b.can_start("en-ru", True, True) is None
    assert b.can_start("ru-en", True, True) is None  # Russian → English too
    assert b.wanted()


async def test_a_sentence_already_running_when_b_starts_stays_with_the_local_voice(tmp_path):
    """Real e2e 2026-11-19 (en_5min): B came back at 213.5 s; the local sentence 211.3-214.9 s was left to B, which
    heard only its last second. It must stay with the local voice (a few words twice, never lost)."""
    now = [213.5]
    sm = fake_manager(now)
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    await c._on_hearing("live")  # noqa: SLF001
    assert not c.covers(local(72, 211.3, 214.9))
    assert c.covers(local(74, 215.2, 221.1))


def test_option_b_translates_without_the_meaning_review(tmp_path):
    c = CloudChain(fake_manager([0.0]), Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    assert c.service.review is False


async def test_russian_to_english_joins_pieces_into_whole_sentences(tmp_path):
    """Owner (RU→EN): continuous English voice, whole sentences only, delay OK."""
    sm = fake_manager([0.0])
    sm.session = {"session_id": "s", "direction": "ru-en"}
    sm.translation = SimpleNamespace(bible=None, english_bible=None)
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    got: list[ThoughtTranslation] = []

    async def submit(t: ThoughtTranslation) -> None:
        got.append(t)

    c.service.submit = submit  # type: ignore[method-assign]
    assert type(c.service).__name__ == "RuEnTranslationService" and c.service.review is False
    assert c.hearing.language == "ru"
    await c._heard(0.0, 6.0, "Исход Адама и Давида оказывается")  # noqa: SLF001 - under the 7 s limit, no end yet
    assert got == []
    await c._heard(6.0, 11.0, "несравненно более славным.")  # noqa: SLF001
    assert len(got) == 1
    t = got[0]
    assert (t.start_s, t.end_s, t.source_language, t.target_language) == (0.0, 11.0, "ru", "en")
    assert t.en_text == "Исход Адама и Давида оказывается несравненно более славным."
    await c._heard(11.0, 16.0, "Почему именно Адам")  # noqa: SLF001
    assert len(got) == 1
    await c._heard(16.0, 19.0, "и Давид")  # noqa: SLF001 - 8 s without a sentence end: sent anyway (7 s cap)
    assert len(got) == 2 and got[1].en_text == "Почему именно Адам и Давид"


class FakeOpenAiText:
    """Answers like OpenAI chat completions (structured output)."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.bodies: list[dict[str, Any]] = []

    async def post(self, _url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
        self.bodies.append(json)
        content = self.answers.pop(0)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            },
        )

    async def aclose(self) -> None:
        return None


async def test_openai_can_translate_in_b_with_the_same_json_safety(tmp_path):
    from churchtranslate.paid.openai_text import OpenAiTextTranslator  # noqa: PLC0415

    fake = FakeOpenAiText([json.dumps({"translation": "Он — отец сирот."}), "Wait, unclear"])
    usage = Usage(tmp_path / "u.json")
    t = OpenAiTextTranslator(KEY, usage, client=fake)
    msgs = [
        {"role": "system", "content": SYSTEM_RULES},
        {"role": "user", "content": "He is a father of the fatherless."},
    ]
    assert (await t.complete(msgs)).text == "Он — отец сирот."
    assert fake.bodies[0]["model"] == "gpt-6-luna" and fake.bodies[0]["response_format"]["type"] == "json_schema"
    assert (await t.complete(msgs)).text == ""  # not JSON: never spoken
    assert usage.this_month_usd() > 0


def test_b_uses_openai_for_the_translation_when_chosen_and_then_needs_no_claude_key(tmp_path):
    sm = fake_manager([0.0])
    sm.settings.settings.paid_ai.b_translator = "openai"
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, None, openai_client=FakeOpenAiText([]))
    assert c.claude.name == "openai" and c.translator.main is c.claude and c.service.translator is c.translator
    b = PaidBridge(sm, usage=Usage(tmp_path / "u2.json"))
    keys.save("openai", KEY)
    assert b.can_start("en-ru", True, True) is None  # no Claude key needed


async def test_fast_first_connection_still_covers_the_service_from_its_first_second(tmp_path):
    """Live 2026-11-19 (B, 9SV, 2nd run): B connected fast, the local voice still said the first sentence too
    (+7 s delay for everything after it)."""
    clock = [0.0]

    async def on_text(*_a: object) -> None:
        return None

    async def on_state(_s: str) -> None:
        return None

    async with FakeTranscribe() as fake:
        h = CloudHearing(KEY, "en", [], lambda: clock[0], on_text, Usage(tmp_path / "u.json"), lambda: 5.0,
                         on_state, connect=fake.connect, max_turn_s=3.0)  # fmt: skip
        h.start()
        clock[0] += 0.1
        h.feed(speech(0.1))  # the first 100 ms arrive before the connection is up
        while h.status.state != "live":
            await asyncio.sleep(0.01)
        assert h.heard_from is not None and h.heard_from <= 0.0  # B hears from the first sample
        await h.stop()


# --- Russian → English: joining pieces into sentences (2026-11-21: full stops fall INSIDE 8 s pieces) -------------
def test_split_joined_cuts_at_sentence_end_inside_a_piece() -> None:
    ready, rest = split_joined([(0.0, 8.0, "Хотел верить. И он говорит, надо")])
    assert ready is not None and ready[2] == "Хотел верить."
    assert 0.0 < ready[1] < 8.0  # time of the cut by the share of characters
    assert rest == [(ready[1], 8.0, "И он говорит, надо")]


def test_split_joined_waits_for_sentence_end_then_comma_then_max() -> None:
    assert split_joined([(0.0, 3.0, "А сыны Израилевы, и")]) == (None, [(0.0, 3.0, "А сыны Израилевы, и")])  # short
    ready, rest = split_joined([(0.0, 7.0, "Перехитрим же его, чтобы он не размножался, иначе")])
    assert ready is not None and ready[2] == "Перехитрим же его, чтобы он не размножался,"  # ≥ 6 s: last comma
    assert [p[2] for p in rest] == ["иначе"]
    ready, rest = split_joined([(0.0, 6.0, "соединятся они с нашими"), (6.0, 10.5, "неприятелями и выйдут")])
    assert ready == (0.0, 10.5, "соединятся они с нашими неприятелями и выйдут") and rest == []  # 10 s cap


def test_split_joined_whole_text_when_it_ends_a_sentence() -> None:
    parts = [(0.0, 2.0, "А сыны Израилевы"), (2.0, 6.0, "расплодились. И умножились.")]
    assert split_joined(parts) == ((0.0, 6.0, "А сыны Израилевы расплодились. И умножились."), [])


# --- live service 2026-11-22 (partner church, Russian → English): Precision fixes ------------------------------------
async def test_claude_gets_room_to_think_before_a_bible_verse_answer(tmp_path):
    """Live 2026-11-22 (Romans 12:1 read aloud): Claude thought ~800 tokens and the 304-token cap ended the answer
    inside its thinking — no text, twice, and the voice switched to the local AI."""
    from churchtranslate.paid.claude import TRANSLATION_MIN_TOKENS  # noqa: PLC0415
    from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN  # noqa: PLC0415

    fake = FakeClaude()
    c = ClaudeTranslator(KEY, Usage(tmp_path / "u.json"), client=fake)
    await c.complete([{"role": "system", "content": SYSTEM_RULES_RU_EN}, {"role": "user", "content": "x"}], 148)
    await c.complete([{"role": "system", "content": "Review rules"}, {"role": "user", "content": "x"}], 148)
    assert fake.calls[0]["max_tokens"] >= TRANSLATION_MIN_TOKENS >= 2000
    assert fake.calls[1]["max_tokens"] == 296  # the meaning review keeps its own small cap


def test_split_joined_never_cuts_before_a_chto_clause() -> None:
    """Live 2026-11-22 11:29:12: «там видно, | что это человек» → "you can see that, / that this is a man"."""
    ready, rest = split_joined([(0.0, 4.8, "Говорить но когда читаешь, там видно, что это")])
    assert ready is not None and ready[2] == "Говорить но когда читаешь,"
    assert [p[2] for p in rest] == ["там видно, что это"]
    assert split_joined([(0.0, 4.5, "Он сказал, что это")])[0] is None  # no other comma: waits (7 s cap still holds)


class FakeLocal:
    name, model = "mlx_lm", "local-model"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Any:
        from churchtranslate.translation.providers import Completion  # noqa: PLC0415

        self.calls += 1
        return Completion(text="Brothers, present your bodies.", raw="", first_token_ms=None, total_ms=300.0,
                          generation_tokens=5, generation_tps=None, peak_memory_gb=None,
                          finish_reason="stop")  # fmt: skip


def ru_en_chain(tmp_path, now: list[float], claude: Any, local_translator: Any = None) -> tuple[CloudChain, Any]:
    sm = fake_manager(now)
    sm.session = {"session_id": "s", "direction": "ru-en"}
    sm.translation = SimpleNamespace(bible=None, english_bible=None, translator=local_translator)
    return CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=claude), sm


async def test_an_empty_claude_answer_is_translated_locally_and_spoken_once_in_its_place(tmp_path):
    """Live 2026-11-22 10:46: Claude's empty answer switched B to the local voice: "Here I already, this word …
    brothers" was said twice and "What does he say here?" was lost on the way back. Now the local model translates
    that same piece; B stays live; nothing is said twice or lost."""
    now = [10.0]
    local_tr = FakeLocal()
    c, sm = ru_en_chain(tmp_path, now, FakeClaude(['{"translation": ""}', '{"translation": ""}', "{}", "{}"]),
                        local_tr)  # fmt: skip
    await c._on_hearing("live")  # noqa: SLF001
    c.service.start()
    t = cloud(30, 11.0, 15.0, TranslationStatus.PENDING)
    t.en_text, t.ru_text, t.source_language, t.target_language = "Братья, представьте тела ваши.", None, "ru", "en"
    await c.service.submit(t)
    t2 = cloud(31, 15.0, 18.0, TranslationStatus.PENDING)
    t2.en_text, t2.ru_text, t2.source_language, t2.target_language = "И далее.", None, "ru", "en"
    await c.service.submit(t2)
    await c.service.drain(5)
    assert c.live and c.claude_ok and local_tr.calls >= 2
    assert [x.sequence for x in sm.published] == [30, 31] and sm.published[
        0
    ].ru_text == "Brothers, present your bodies."
    assert sm.published[0].model == "local-model"  # which model wrote it is recorded
    assert c.translator.resting and "not answering" in (c.error() or "")  # 2 failures: Claude rests 30 s


async def test_without_the_local_model_a_claude_failure_still_hands_over_as_before(tmp_path):
    now = [10.0]
    c, _sm = ru_en_chain(tmp_path, now, FakeClaude(fail=True), None)
    await c._on_hearing("live")  # noqa: SLF001
    c.service.start()
    t = cloud(31, 11.0, 15.0, TranslationStatus.PENDING)
    t.ru_text = None
    await c.service.submit(t)
    await c.service.drain(5)
    assert not c.live and not c.claude_ok


async def test_a_piece_b_never_heard_back_is_said_by_the_local_voice(tmp_path):
    """Live 2026-11-22 11:38:16: OpenAI dropped the piece «Когда прощены нам грехи»; later pieces moved the hand-over
    point past it, so neither voice said it."""
    now = [1030.0]
    c, sm = ru_en_chain(tmp_path, now, FakeClaude())
    await c._on_hearing("live")  # noqa: SLF001
    assert c.covers(local(283, 1030.2, 1043.4)) and c.covers(local(290, 1065.0, 1078.6))
    await c._gap(1041.9, 1045.5)  # noqa: SLF001
    assert [t.sequence for t in sm.published] == [283] and "standby" not in sm.published[0].release
    assert not c.covers(local(286, 1043.5, 1052.2))  # translated later, overlaps the lost piece: local voice
    assert c.covers(local(291, 1080.0, 1085.0))


async def test_a_sentence_b_heard_across_the_switch_back_is_spoken(tmp_path):
    now = [10.0]
    c, sm = ru_en_chain(tmp_path, now, FakeClaude())
    await c._on_hearing("live")  # noqa: SLF001
    c.live_from_s = 30.2  # Claude came back at 30.2 s
    await c._emit(cloud(6, 20.8, 29.0))  # noqa: SLF001 - before: the local voice said it
    await c._emit(cloud(7, 28.9, 44.0))  # noqa: SLF001 - across the switch: B says it (was lost)
    assert [t.sequence for t in sm.published] == [7]


async def test_russian_to_english_sentences_carry_the_voice_reserve(tmp_path):
    now = [10.0]
    c, sm = ru_en_chain(tmp_path, now, FakeClaude())
    await c._on_hearing("live")  # noqa: SLF001
    await c._emit(cloud(8, 12.0, 15.0))  # noqa: SLF001
    assert sm.published[0].release["speak_from_s"] == 12.0 + chain_mod.RESERVE_S
    en = fake_manager([10.0])  # English → Russian: unchanged, no reserve
    c2 = CloudChain(en, Usage(tmp_path / "u2.json"), KEY, KEY, claude_client=FakeClaude())
    await c2._on_hearing("live")  # noqa: SLF001
    await c2._emit(cloud(9, 12.0, 15.0))  # noqa: SLF001
    assert "speak_from_s" not in en.published[0].release


async def test_a_verse_read_across_two_pieces_waits_for_its_last_words(tmp_path):
    """Live 2026-11-22 (Acts 20:20): «…и чему не учил бы вас. | Всенародный по домам.» — the first part got the whole
    ESV verse, the second said "publicly and from house to house" again."""
    c, _sm = ru_en_chain(tmp_path, [0.0], FakeClaude())
    got: list[ThoughtTranslation] = []

    async def submit(t: ThoughtTranslation) -> None:
        got.append(t)

    c.service.submit = submit  # type: ignore[method-assign]
    part1 = "В этой книге как я не пропустил ничего полезного, о чём вам не проповедовал бы и чему не учил бы вас."
    await c._heard(225.5, 236.0, part1)  # noqa: SLF001
    assert got == []  # held for the rest of the verse
    await c._heard(236.0, 237.6, "Всенародный по домам.")  # noqa: SLF001
    assert len(got) == 1 and got[0].en_text == f"{part1} Всенародный по домам." and got[0].end_s == 237.6
    await c._heard(240.0, 243.0, "В общем, это важно.")  # noqa: SLF001 - no verse: at once
    assert len(got) == 2


async def test_a_held_verse_goes_after_the_hold_when_he_stops_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(chain_mod, "VERSE_HOLD_S", 0.05)
    c, _sm = ru_en_chain(tmp_path, [0.0], FakeClaude())
    got: list[ThoughtTranslation] = []

    async def submit(t: ThoughtTranslation) -> None:
        got.append(t)

    c.service.submit = submit  # type: ignore[method-assign]
    await c._heard(0.0, 8.0, "как я не пропустил ничего полезного, о чём вам не проповедовал бы и чему не учил бы вас.")  # noqa: SLF001
    await asyncio.sleep(0.2)
    assert len(got) == 1  # never lost


def test_russian_pieces_end_at_a_shorter_pause_once_long(tmp_path):
    """Live 2026-11-22: 14 % of pieces ran past 6 s (no 0.5 s pause); after 4 s a 0.3 s pause ends a piece (Russian)."""

    async def nothing(*_a: object) -> None:
        return None

    def run(long_piece_s: float | None) -> list[float]:
        clock = [0.0]
        h = CloudHearing(KEY, "ru", [], lambda: clock[0], nothing, Usage(tmp_path / "u.json"), lambda: 5.0, nothing,
                         long_piece_s=long_piece_s)  # fmt: skip
        h._conn = SimpleNamespace()  # type: ignore[assignment]  # noqa: SLF001 - connected (only the cutting is tested)
        cuts = []
        for k in range(100):  # 2 s speech + 0.3 s pause, repeated
            clock[0] += 0.1
            h.feed(speech(0.1, loud=(k % 23) < 20))
            if h._commit_due:  # noqa: SLF001
                cuts.append(round(clock[0], 1))
                h._turn_start, h._commit_due = None, False  # noqa: SLF001
        return cuts

    assert run(None)[0] >= 7.9  # 0.3 s pauses never end a piece: cut at the 8 s cap
    assert run(4.0)[0] < 6.0  # the first 0.3 s pause after 4 s ends it
