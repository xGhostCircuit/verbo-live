"""Paid option A (OpenAI live voice) and its local-AI backup.

TEST FIXTURE: a fake OpenAI translation server on localhost (websockets) and a silent fake speaker. No audio goes to
OpenAI, nothing is charged; nothing here is a measurement of the real service (rule 4).
"""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import websockets

from churchtranslate.contracts import ThoughtTranslation, TranslationStatus
from churchtranslate.paid import keys, openai_voice
from churchtranslate.paid.bridge import FAILOVER_BACK_S, PaidBridge
from churchtranslate.paid.openai_voice import CHUNK, OpenAiVoice, StreamOut
from churchtranslate.paid.usage import Usage, within_limit
from churchtranslate.settings.schema import AppSettings

KEY = "sk-test-" + "x" * 40


@pytest.fixture(autouse=True)
def file_secrets(monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")  # never the real Keychain in tests


# ---------------------------------------------------------------------------------------------------- keys, usage
def test_key_is_stored_privately_and_only_its_end_is_shown():
    assert keys.describe("openai") == {"saved": False, "ends_with": None}
    with pytest.raises(ValueError):
        keys.save("openai", "not a key")
    keys.save("openai", KEY)
    assert keys.load("openai") == KEY
    assert keys.describe("openai") == {"saved": True, "ends_with": KEY[-4:]}
    keys.remove("openai")
    assert keys.load("openai") is None


def test_church_installer_key_is_copied_once_and_stays_removed(tmp_path, monkeypatch):
    # owner 2026-11-20: church-edition installers carry the church's keys; copied once into this computer
    res = tmp_path / "res"
    (res / "paid_keys").mkdir(parents=True)
    (res / "paid_keys" / "openai.key").write_text(KEY + "\n")
    monkeypatch.setenv("CT_RESOURCES", str(res))
    assert keys.load("anthropic") is None  # the installer has no Claude key: nothing invented
    assert keys.load("openai") == KEY
    assert keys.describe("openai") == {"saved": True, "ends_with": KEY[-4:]}
    keys.remove("openai")  # the operator removes it: it does not come back from the installer
    assert keys.load("openai") is None


def test_no_installer_key_means_no_key(monkeypatch):
    monkeypatch.delenv("CT_RESOURCES", raising=False)  # Free edition / developer run
    assert keys.load("openai") is None


def test_spending_is_counted_and_a_zero_limit_never_allows_paid(tmp_path):
    u = Usage(tmp_path / "u.json")
    assert not within_limit(u, 0.0)  # default: paid AI never runs
    assert within_limit(u, 5.0)
    u.add_openai_audio(600)  # 10 minutes
    assert u.this_month_usd() == pytest.approx(0.34)
    assert Usage(tmp_path / "u.json").summary()["openai_minutes"] == 10.0  # kept across restarts
    assert not within_limit(u, 0.30)


def test_paid_settings_default_to_free_local_and_zero_limit():
    s = AppSettings()
    assert s.paid_ai.engine == "local" and s.paid_ai.monthly_limit_usd == 0.0


# ---------------------------------------------------------------------------------------------------- fake OpenAI
class FakeOpenAI:
    """Answers like gpt-realtime-translate (session.update) or GPT-Live (session.start): for every 200 ms of audio
    sent, 200 ms of 'translated voice' (a tone while the input is loud, silence otherwise) and a word of text after
    speech. GPT-Live also sends what it heard: a source word with its end time for every loud chunk."""

    def __init__(self) -> None:
        self.headers: list[str | None] = []
        self.sessions = 0
        self.received_s = 0.0
        self.drop_after_chunks: int | None = None  # close abruptly (internet lost)
        self.server: Any = None
        self.started: list[dict] = []
        self.append_types: set[str] = set()

    async def handler(self, ws: Any) -> None:
        self.sessions += 1
        gen = self.sessions
        self.headers.append(ws.request.headers.get("Authorization"))
        chunks = 0
        loud_run = 0
        async for msg in ws:
            e = json.loads(msg)
            if e["type"] == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": {"expires_at": 0}}))
            elif e["type"] == "session.start":
                self.started.append(e["session"])
                await ws.send(json.dumps({"type": "session.started", "session": {"id": "live_x", "expires_at": 0}}))
            elif e["type"] in ("session.input_audio_buffer.append", "session.input_audio.append"):
                self.append_types.add(e["type"])
                pcm = np.frombuffer(base64.b64decode(e["audio"]), np.int16)
                self.received_s += len(pcm) / 24000
                chunks += 1
                if self.drop_after_chunks and chunks >= self.drop_after_chunks:
                    await ws.close()  # no session.close: like a cable pulled out
                    return
                loud = float(np.abs(pcm).mean()) > 300
                out = (np.ones(len(pcm)) * (3000 + gen)).astype(np.int16) if loud else np.zeros(len(pcm), np.int16)
                await ws.send(json.dumps({"type": "session.output_audio.delta",
                                          "delta": base64.b64encode(out.tobytes()).decode()}))  # fmt: skip
                loud_run = loud_run + 1 if loud else 0
                if loud and e["type"] == "session.input_audio.append":
                    end_ms = int(self.received_s * 1000)
                    await ws.send(json.dumps({"type": "session.input_transcript.delta", "delta": f" word{chunks}.",
                                              "start_ms": end_ms - 200, "end_ms": end_ms}))  # fmt: skip
                if loud_run == 1:
                    await ws.send(json.dumps({"type": "session.output_transcript.delta", "delta": f" слово{gen}"}))
            elif e["type"] == "session.close":
                await ws.send(json.dumps({"type": "session.closed"}))
                await ws.close()
                return

    async def __aenter__(self) -> FakeOpenAI:
        self.server = await websockets.serve(self.handler, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *a: object) -> None:
        self.server.close()
        await self.server.wait_closed()

    def connect(self, _url: str, key: str) -> Any:
        return websockets.connect(f"ws://127.0.0.1:{self.port}", additional_headers={"Authorization": f"Bearer {key}"},
                                  open_timeout=3)  # fmt: skip


class FakeSpeaker:
    def __init__(self) -> None:
        self.written: list[np.ndarray] = []

    def open(self, _idx: int) -> tuple[Any, int]:
        spk = self

        class S:
            def write(self, data: np.ndarray) -> None:
                spk.written.append(data.copy())
                import time  # noqa: PLC0415

                time.sleep(len(data) / 24000)  # a real output blocks in real time

            def close(self) -> None:
                pass

        return S(), 24000


def speech(seconds: float, loud: bool = True) -> np.ndarray:
    n = int(seconds * 16000)
    return (np.sin(np.arange(n) / 5) * 0.3).astype(np.float32) if loud else np.zeros(n, np.float32)


async def stream(voice: OpenAiVoice, audio: np.ndarray) -> None:
    """Feed like the audio engine: 100 ms blocks in real time."""
    for i in range(0, len(audio), 1600):
        voice.feed(audio[i : i + 1600])
        await asyncio.sleep(0.1)


def make_voice(fake: FakeOpenAI, tmp_path: Any, phrases: list, states: list, limit: float = 5.0,
               held: Any = lambda: False, model: str = "translate") -> tuple[OpenAiVoice, FakeSpeaker]:  # fmt: skip
    spk = FakeSpeaker()
    out = StreamOut(lambda: [1], lambda: 1.0, lambda: False, held, phrases.append, open_stream=spk.open)

    async def on_state(s: str) -> None:
        states.append(s)

    v = OpenAiVoice(KEY, "ru", out, Usage(tmp_path / "u.json"), lambda: limit, on_state, tmp_path / "log.jsonl",
                    connect=fake.connect, model=model)  # fmt: skip
    return v, spk


async def test_gpt_live_interpreter_one_fixed_voice_glossary_and_what_it_heard(tmp_path):
    """Owner 2026-11-19: A speaks fluently like the ChatGPT app, one voice (GPT-Live, prompted as interpreter)."""
    async with FakeOpenAI() as fake:
        phrases: list = []
        v, spk = make_voice(fake, tmp_path, phrases, [], model="live")
        v.start()
        await stream(v, np.concatenate([speech(1.0), speech(1.0, loud=False)]))
        heard = v.take_source(" ".join(p.text for p in phrases) or "слово")
        await v.stop()
    (sess,) = fake.started
    assert sess["model"] == "gpt-live-1.1" and sess["audio"]["output"]["voice"] == "marin"  # fixed Russian voice
    assert sess["audio"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert "Jehovah = Господь" in sess["instructions"] and "brisk" in sess["instructions"]
    assert fake.append_types == {"session.input_audio.append"}
    assert np.max(np.concatenate(spk.written)) > 0.05 and [p.text for p in phrases] == ["слово1"]
    assert heard[0].startswith("word") and heard[1] is not None and 0 < heard[1] <= 1.3
    assert v.status.session_cost_usd == pytest.approx(v.status.sent_s / 60 * 0.05, abs=0.001)
    assert '"heard"' in (tmp_path / "log.jsonl").read_text()


def test_english_voice_is_fixed_too():
    from churchtranslate.paid import live_prompts  # noqa: PLC0415

    assert live_prompts.VOICES["en"] == "cedar" and "ENGLISH ONLY" in live_prompts.instructions("en")
    assert "ТОЛЬКО РУССКИЙ" in live_prompts.instructions("ru")
    assert "never leave an English word untranslated" in live_prompts.instructions("ru")
    assert "never leave a Russian word untranslated" in live_prompts.instructions("en")
    assert "The pastor speaks English the whole time." in live_prompts.instructions("ru")


def _voice_with_heard(words: list[tuple[str, float]], fed_s: float, tmp_path: Any) -> OpenAiVoice:
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, lambda p: None)

    async def on_state(_s: str) -> None:
        return None

    v = OpenAiVoice(KEY, "ru", out, Usage(tmp_path / "u.json"), lambda: 5.0, on_state)
    v._heard.extend(words)  # noqa: SLF001
    v._fed_s = fed_s  # noqa: SLF001
    return v


def test_source_pairing_follows_word_count_and_snaps_to_a_sentence_end(tmp_path):
    h = [("I", 1.0), ("am", 1.2), ("here.", 1.5), ("You", 2.0), ("are", 2.2), ("there", 2.4), ("now.", 2.8)]
    v = _voice_with_heard(list(h), 4.0, tmp_path)
    # 4 Russian words ≈ 4 English words; the nearest sentence end is after "here." (3 words)
    assert v.take_source("Я здесь сейчас уже") == ("I am here.", 1.5)
    assert v.take_source("Вы там сейчас") == ("You are there now.", 2.8)
    assert v.take_source("ещё") == ("", None)


def test_source_words_heard_long_ago_always_go_with_the_next_phrase(tmp_path):
    h = [(f"w{i}", float(i)) for i in range(30)]
    v = _voice_with_heard(list(h), 30.0, tmp_path)
    text, end = v.take_source("одно")
    assert end == 19.0 and text.startswith("w0 ")  # no drift: every word older than SOURCE_STALE_S goes now
    assert v._heard[0] == ("w20", 20.0)  # noqa: SLF001


async def test_voice_streams_plays_and_cuts_phrases_with_text(tmp_path):
    async with FakeOpenAI() as fake:
        phrases: list = []
        states: list = []
        v, spk = make_voice(fake, tmp_path, phrases, states)
        v.start()
        await stream(v, np.concatenate([speech(1.0), speech(1.0, loud=False), speech(1.0), speech(1.0, False)]))
        await v.stop()
    assert states[:2] == ["connecting", "live"] and states[-1] == "stopped"
    assert fake.headers == [f"Bearer {KEY}"]  # the key only in the Authorization header
    assert 3.5 <= fake.received_s <= 4.5  # everything sent, nothing twice
    played = np.concatenate(spk.written)
    assert np.max(played) > 0.05  # the translated voice reached the speaker
    # a 1 s pause with no sentence end inside the English no longer cuts it (owner 2026-11-22: whole sentences)
    assert [p.text for p in phrases] == ["слово1 слово1"]
    assert all(2.5 <= p.duration_s <= 4.2 for p in phrases)  # both words and the pause between them
    log = (tmp_path / "log.jsonl").read_text()
    assert "слово1" in log and KEY not in log and "x" * 40 not in log  # text logged, key never
    assert Usage(tmp_path / "u.json").summary()["openai_minutes"] > 0


async def test_lost_connection_goes_offline_then_reconnects(tmp_path):
    async with FakeOpenAI() as fake:
        fake.drop_after_chunks = 5
        states: list = []
        v, _ = make_voice(fake, tmp_path, [], states)
        v.start()
        await stream(v, speech(1.5))
        fake.drop_after_chunks = None
        await stream(v, speech(2.5))
        await v.stop()
    assert "offline" in states and states.index("offline") < len(states) - 1
    assert states.count("live") >= 2 and v.status.reconnects >= 1 and fake.sessions >= 2


async def test_spending_limit_stops_paid_and_hands_over(tmp_path):
    async with FakeOpenAI() as fake:
        states: list = []
        Usage(tmp_path / "u.json").add_openai_audio(60 * 30)  # $1.02 used this month
        v, _ = make_voice(fake, tmp_path, [], states, limit=1.0)
        v.start()
        await stream(v, speech(0.5))
        await v.stop()
    assert "limit" in states and "live" not in states and fake.sessions == 0


async def test_rotation_before_the_60_minute_end_keeps_the_old_voice_first(tmp_path, monkeypatch):
    monkeypatch.setattr(openai_voice, "ROTATE_AFTER_S", 1.0)
    monkeypatch.setattr(openai_voice, "ROTATE_LATEST_S", 1.5)
    async with FakeOpenAI() as fake:
        v, spk = make_voice(fake, tmp_path, [], [])
        v.start()
        await stream(v, speech(3.0))
        await v.stop()
    assert fake.sessions >= 2
    played = np.round(np.concatenate(spk.written) * 32768 / 0.7).astype(int)
    tags = [x - 3000 for x in played if 3000 < x < 3010]
    assert tags and tags == sorted(tags)  # session 1's voice completely before session 2's


# ---------------------------------------------------------------------------------------------------- local backup
class FakeSpeech:
    def __init__(self) -> None:
        self.order: list = []
        self.current = None
        self.gate = asyncio.Event()
        self.gate.set()
        self.muted = self.paused = False


def fake_manager(now: list[float]) -> Any:
    published: list[ThoughtTranslation] = []
    s = AppSettings()
    s.paid_ai.engine, s.paid_ai.monthly_limit_usd = "openai_voice", 5.0

    async def publish(t: ThoughtTranslation) -> None:
        published.append(t)

    sm = SimpleNamespace(settings=SimpleNamespace(settings=s), bus=SimpleNamespace(publish=lambda *a: None),
                         speech=FakeSpeech(), retiring=None, _audio_now=lambda: now[0], session={"session_id": "s"},
                         _publish_translation=publish, published=published)  # fmt: skip
    return sm


def local(seq: int, start: float, end: float) -> ThoughtTranslation:
    return ThoughtTranslation(session_id="s", sequence=seq, source_segment_ids=[], start_s=start, end_s=end,
                              en_text=f"English {seq}", ru_text=f"Русский {seq}",
                              status=TranslationStatus.TRANSLATED)  # fmt: skip


async def test_local_ai_is_silent_standby_while_openai_speaks_then_takes_over_without_gaps():
    now = [10.0]
    sm = fake_manager(now)
    b = PaidBridge(sm)
    assert not b.covers(local(1, 2.0, 8.0))  # before OpenAI was live: the local voice speaks it
    await b._on_state("live")  # noqa: SLF001
    assert b.live_from_s == 10.0
    assert b.covers(local(2, 11.0, 15.0)) and b.covers(local(3, 15.0, 30.0)) and b.covers(local(4, 31.0, 38.0))
    assert sm.published == []  # standby: kept, not spoken or shown
    now[0] = 40.0  # internet lost at 40 s
    await b._on_state("offline")  # noqa: SLF001
    # what OpenAI heard in the last FAILOVER_BACK_S may never have been spoken: those local sentences are spoken;
    # sentence 3 (ended at 30 s) OpenAI had long finished, so it is not said twice
    assert [t.sequence for t in sm.published] == [4]
    assert all(t.end_s > 40.0 - FAILOVER_BACK_S for t in sm.published)
    assert not b.covers(local(5, 39.0, 45.0))  # from now on the local voice speaks everything


async def test_back_online_switches_at_once_but_local_finishes_its_sentences_first():
    now = [100.0]
    sm = fake_manager(now)
    b = PaidBridge(sm)
    sm.speech.order = ["sentence from before the reconnect"]
    await b._on_state("live")  # noqa: SLF001
    assert b.hold_openai  # OpenAI's voice waits: no two voices, nothing of the local backlog lost
    assert not b.covers(local(7, 95.0, 101.0))  # speech from before the reconnect stays with the local voice
    assert b.covers(local(8, 101.0, 106.0))
    sm.speech.order = []
    await asyncio.sleep(0.25)
    assert not b.hold_openai


def test_option_a_refuses_cleanly_when_it_cannot_run(tmp_path):
    sm = fake_manager([0.0])
    b = PaidBridge(sm, Usage(tmp_path / "u.json"))
    assert "real-time" in (b.can_start("en-ru", False, True) or "")
    assert "key" in (b.can_start("en-ru", True, True) or "")
    keys.save("openai", KEY)
    assert b.can_start("en-ru", True, True) is None
    assert b.can_start("ru-en", True, True) is None  # step 2: Russian → English too
    sm.settings.settings.paid_ai.monthly_limit_usd = 0.0
    assert "limit" in (b.can_start("en-ru", True, True) or "")


def test_chunk_is_200_ms_of_24khz():
    assert CHUNK == 4800


async def test_openai_phrases_share_one_numbering_with_the_local_translations():
    """Live e2e 2026-11-19: phrases reused the local sequence number -> sessions.db UNIQUE error, phrase lost."""
    from churchtranslate.paid.openai_voice import Phrase  # noqa: PLC0415

    sm = fake_manager([20.0])
    saved: list[int] = []
    sm.grouper = SimpleNamespace(sequence=7)
    sm.store = SimpleNamespace(upsert_translation=lambda t: saved.append(t.sequence), upsert_speech=lambda s: None)

    async def speech(*_a: object) -> None:
        return None

    sm.listeners = SimpleNamespace(translation=lambda t: None, speech=speech)
    b = PaidBridge(sm)
    for _ in range(2):
        await b._phrase(Phrase(text="Он силён.", audio=np.zeros(2400, np.float32), started_at=0.0, duration_s=0.1))  # noqa: SLF001
    assert saved == [7, 8] and sm.grouper.sequence == 9  # the next local translation gets 9


async def test_russian_to_english_phrases_carry_english_as_the_translation():
    from churchtranslate.paid.openai_voice import Phrase  # noqa: PLC0415

    sm = fake_manager([20.0])
    sm.session = {"session_id": "s", "direction": "ru-en"}
    saved: list[ThoughtTranslation] = []
    sm.grouper = SimpleNamespace(sequence=0)
    sm.store = SimpleNamespace(upsert_translation=saved.append, upsert_speech=lambda s: None)

    async def speech(*_a: object) -> None:
        return None

    sm.listeners = SimpleNamespace(translation=lambda t: None, speech=speech)
    await PaidBridge(sm)._phrase(Phrase(text="God is love.", audio=np.zeros(2400, np.float32), started_at=0.0,  # noqa: SLF001
                                        duration_s=0.1))  # fmt: skip
    t = saved[0]
    assert (t.source_language, t.target_language, t.ru_text) == ("ru", "en", "God is love.")


async def test_start_of_service_is_kept_while_the_first_connection_opens(tmp_path):
    """Live e2e 2026-11-19 (ru_5min): OpenAI connected 1.2 s in and the first sentence was spoken by both voices."""
    async with FakeOpenAI() as fake:
        slow = fake.connect

        async def connect_slowly(url: str, key: str) -> Any:
            await asyncio.sleep(1.5)
            return await slow(url, key)

        states: list = []
        v, _ = make_voice(fake, tmp_path, [], states)
        v._connect = connect_slowly  # noqa: SLF001
        v.start()
        await stream(v, speech(3.0))
        await v.stop()
    assert v.from_start and 2.8 <= fake.received_s <= 3.2  # the first 1.5 s were sent too, once


async def test_gpt_live_phrases_pair_with_the_pastors_words_and_transcript_blocks():
    """Owner 2026-11-19: side by side, the block being spoken highlighted on both sides (it was empty with A)."""
    from churchtranslate.paid.openai_voice import Phrase  # noqa: PLC0415

    sm = fake_manager([20.0])
    saved: list[ThoughtTranslation] = []
    sm.grouper = SimpleNamespace(sequence=0)
    sm.store = SimpleNamespace(upsert_translation=saved.append, upsert_speech=lambda s: None)

    async def speech(*_a: object) -> None:
        return None

    sm.listeners = SimpleNamespace(translation=lambda t: None, speech=speech)
    b = PaidBridge(sm)
    b.started_at_s = 100.0
    b.voice = SimpleNamespace(live=True, model_name="gpt-live-1.1",
                              take_source=lambda text: ("God is love.", 3.0))  # type: ignore[assignment]  # fmt: skip
    for sid, start, end in (("a", 100.0, 102.0), ("b", 102.0, 103.2), ("c", 103.5, 106.0)):
        b.source_segment(SimpleNamespace(segment_id=sid, start_s=start, end_s=end))
    await b._phrase(Phrase(text="Бог есть любовь.", audio=np.zeros(2400, np.float32), started_at=0.0,  # noqa: SLF001
                           duration_s=0.1))  # fmt: skip
    t = saved[0]
    assert t.en_text == "God is love." and t.source_segment_ids == ["a", "b"] and t.model == "gpt-live-1.1"
    assert [s for s, _, _ in b.unpaired] == ["c"]  # the next block waits for the next phrase


def test_option_b_pieces_pair_by_time_even_when_the_transcript_comes_later():
    """Live 2026-11-19 (B, 9SV): the English side was one long block, never highlighted."""
    sm = fake_manager([0.0])
    events: list[Any] = []
    sm.bus = SimpleNamespace(publish=lambda kind, x: events.append(x))
    sm.store = SimpleNamespace(upsert_translation=lambda t: None)
    b = PaidBridge(sm)
    b.chain = SimpleNamespace()  # type: ignore[assignment] - B is running
    b.source_segment(SimpleNamespace(segment_id="s1", start_s=0.0, end_s=4.0))
    t1 = local(1, 0.0, 4.5)
    b.pair(t1, 0.0, 4.5)
    assert t1.source_segment_ids == ["s1"]
    t2 = local(2, 4.5, 9.0)
    b.pair(t2, 4.5, 9.0)  # translated before the local recognizer finished this sentence
    b.source_segment(SimpleNamespace(segment_id="s2", start_s=4.6, end_s=8.8))
    assert t2.source_segment_ids == ["s2"] and events[-1] is t2  # attached afterwards, the screen updates in place
    b.source_segment(SimpleNamespace(segment_id="s3", start_s=9.5, end_s=12.0))
    assert [s for s, _, _ in b.unpaired] == ["s3"]  # ahead of the translations: waits for its own


async def test_phrase_text_shows_while_the_voice_speaks_and_the_same_block_is_completed():
    """Owner 2026-11-19: "russian that its speaking need to show up — it only showing up after it speaks"."""
    from churchtranslate.paid.openai_voice import Phrase  # noqa: PLC0415

    sm = fake_manager([20.0])
    shown: list[ThoughtTranslation] = []
    events: list[tuple[str, Any]] = []
    sm.bus = SimpleNamespace(publish=lambda kind, x: events.append((kind, x)))
    sm.grouper = SimpleNamespace(sequence=3)
    sm.store = SimpleNamespace(upsert_translation=lambda t: None, upsert_speech=lambda s: None)

    async def speech(*_a: object) -> None:
        return None

    sm.listeners = SimpleNamespace(translation=lambda t: shown.append(t.model_copy()), speech=speech)
    b = PaidBridge(sm)
    b._phrase_progress("Бог", 1000.0)  # noqa: SLF001 - first word spoken: on screen and phones at once
    b._phrase_progress("Бог есть", 1000.0)  # noqa: SLF001
    assert [t.ru_text for t in shown] == ["Бог", "Бог есть"] and shown[0].thought_id == shown[1].thought_id
    playing = [x for k, x in events if k == "speech.segment"]
    assert len(playing) == 1 and playing[0].thought_id == shown[0].thought_id  # highlighted from the first word
    b._phrase_done(Phrase(text="Бог есть любовь.", audio=np.zeros(2400, np.float32), started_at=1000.0,  # noqa: SLF001
                          duration_s=0.1))  # fmt: skip
    await asyncio.sleep(0.05)
    final = shown[-1]
    assert final.ru_text == "Бог есть любовь." and final.thought_id == shown[0].thought_id and final.sequence == 3
    b._phrase_progress("Да", 1001.0)  # noqa: SLF001 - the next phrase is a new block
    assert shown[-1].thought_id != final.thought_id and shown[-1].sequence == 4


def test_stream_out_reports_text_as_it_is_played():
    seen: list[str] = []
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, lambda p: None,
                    on_progress=lambda text, _t: seen.append(text))  # fmt: skip
    loud = (np.ones(openai_voice.FRAME * 10) * 3000).astype(np.int16)
    out.text(" Бог")
    out.write(loud)
    out.text(" есть")
    out.write(loud)
    for _ in range(20):
        f = out._next()  # noqa: SLF001
        if f is None:
            break
        out._track(f, True)  # noqa: SLF001
        out._progress()  # noqa: SLF001
    assert seen == ["Бог", "Бог есть"]


def test_a_word_split_by_a_pause_stays_in_one_block():
    """Live 2026-11-19: "Отягощ" | "ает" — a pause inside a word split it over two phrases."""
    phrases: list = []
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, phrases.append)
    out._ph_start, out._ph_text = 1.0, [" Мешает ли", " Отягощ"]  # noqa: SLF001
    out._ph_audio = [np.zeros(openai_voice.FRAME, np.int16)]  # noqa: SLF001
    out._texts.append((10**9, "ает ли это?"))  # noqa: SLF001 - the rest of the word, not yet played
    out._end_phrase()  # noqa: SLF001
    assert phrases[0].text == "Мешает ли" and out._ph_text == ["Отягощ"]  # noqa: SLF001


def test_the_rest_of_a_split_word_may_arrive_after_the_pause():
    """Live 9SV 2026-11-19: "грех" | "овное" — the rest of the word came only after the phrase had ended."""
    phrases: list = []
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, phrases.append)
    out._ph_start, out._ph_text = 1.0, [" это не", " грех"]  # noqa: SLF001
    out._ph_audio = [np.zeros(openai_voice.FRAME, np.int16)]  # noqa: SLF001
    out._end_phrase()  # noqa: SLF001 - nothing after it yet
    assert phrases[0].text == "это не" and out._ph_text == ["грех"]  # noqa: SLF001
    out._ph_start, out._ph_text = 2.0, ["грех", "овное."]  # noqa: SLF001
    out._end_phrase(final=True)  # noqa: SLF001 - end of the service: nothing waits
    assert phrases[1].text == "греховное."


async def test_live_studio_voice_card_shows_option_a_phrase_and_delay_not_the_silent_local_voice():
    """Live 2026-11-19: A was never highlighted and "Behind the pastor" stayed "—" (status said nothing playing)."""
    sm = fake_manager([30.0])
    sm.bus = SimpleNamespace(publish=lambda *a: None)
    sm.grouper = SimpleNamespace(sequence=0)
    sm.listeners = SimpleNamespace(translation=lambda t: None)
    b = PaidBridge(sm)
    b.started_at_s, b.live_from_s = 0.0, 0.0
    b.voice = SimpleNamespace(live=True, take_source=lambda text, consume=True: ("God is love.", 26.0))  # type: ignore[assignment]
    b.source_segment(SimpleNamespace(segment_id="s1", start_s=23.0, end_s=26.0))
    b._phrase_progress("Бог есть", 1000.0)  # noqa: SLF001
    o = b.speech_overlay()
    assert o is not None and o["current"]["thought_id"] == b.speaking["id"] and o["lag_s"] == 4.0  # type: ignore[index]
    assert b.speaking["t"].source_segment_ids == ["s1"]  # type: ignore[index] - the English lights up too


async def test_local_voice_says_nothing_while_the_paid_ai_makes_its_first_connection():
    """Owner 2026-11-19: "make sure that local AI doesnt effect in any way plan A or B" (live: the local voice said
    the first sentence while B connected, then B said it again)."""
    now = [0.0]
    sm = fake_manager(now)
    b = PaidBridge(sm)
    b._hold_first_connection()  # noqa: SLF001 - as start() does
    first = local(1, 0.0, 5.0)
    assert b.covers(first)  # still connecting: held, not spoken
    b.live_from_s = 0.0  # connected; heard from the first second
    await asyncio.sleep(0.3)
    assert sm.published == [] and first.thought_id in b.standby  # the paid AI says it; kept for a failover
    assert b.pre_live is None


async def test_if_the_paid_ai_never_connects_the_local_voice_says_the_start_after_all():
    now = [0.0]
    sm = fake_manager(now)
    b = PaidBridge(sm)
    b._hold_first_connection()  # noqa: SLF001
    first = local(1, 0.0, 5.0)
    assert b.covers(first)
    now[0] = 12.0  # past the start buffer, never connected
    await asyncio.sleep(0.3)
    assert [t.thought_id for t in sm.published] == [first.thought_id]  # nothing lost


def test_source_words_transcribed_after_their_phrase_ended_go_back_to_it(tmp_path):
    """Live 9SV 2026-11-19: OpenAI transcribed the pastor's last words after the Russian phrase had ended; they went
    with the next block and every block after it was one clause off."""
    v = _voice_with_heard([("does", 1.0), ("this", 1.2)], 30.0, tmp_path)
    text, _ = v.take_source("помогает ли это мне?")  # 4 words → about 4 English words, only 2 transcribed yet
    assert text == "does this" and v._owed == 2  # noqa: SLF001
    v._heard.extend([("help", 1.4), ("me?", 1.6), ("Walking", 2.0)])  # noqa: SLF001 - arrive later
    assert v.pay_owed() == ("help me?", 1.6)  # back to the block they belong to
    assert [w for w, _ in v._heard] == ["Walking"] and v._owed == 0  # noqa: SLF001


async def test_after_stop_the_local_voice_does_not_repeat_what_the_paid_ai_said():
    """Live 9SV 2026-11-19 (B): after Stop the local voice said B's last sentence a second time."""
    sm = fake_manager([120.0])
    b = PaidBridge(sm)
    b.live_from_s = 0.0  # the paid AI was speaking
    await b.stop()
    assert b.covers(local(9, 115.0, 125.0))  # the local copy stays unspoken


async def test_after_stop_the_local_voice_still_finishes_if_it_had_taken_over():
    sm = fake_manager([120.0])
    b = PaidBridge(sm)
    b.live_from_s = None  # internet lost earlier: the local voice was speaking
    await b.stop()
    assert not b.covers(local(9, 115.0, 125.0))


def test_a_missing_full_stop_still_ends_a_sentence(tmp_path):
    """Live 9SV 2026-11-19: OpenAI wrote "what's wrong with this And again" — the Russian block ends with the
    question, so its English ends at "this", not at a comma 4 words earlier."""
    words = ["well,", "what's", "wrong", "with", "this", "And", "again,", "this", "isn't"]
    v = _voice_with_heard([(w, float(i)) for i, w in enumerate(words)], 9.0, tmp_path)
    text, _ = v.take_source("ну а что не так?")  # 4 Russian words → about 4 English words, a whole sentence
    assert text == "well, what's wrong with this"


def test_openai_writing_the_english_pastor_in_russian_is_not_shown_as_his_words(tmp_path):
    """Live 9SV 2026-11-19: after 66 s OpenAI's transcript of the English pastor came in Russian; the English column
    showed «этому пути, и мне нужно от этого отказаться»."""
    v = _voice_with_heard([], 70.0, tmp_path)

    class C:
        audio_t0 = 0.0

    v._hear(C, " and I need to say no. этому пути, и мне нужно ", 66000)  # noqa: SLF001
    assert [w for w, _ in v._heard] == ["and", "I", "need", "to", "say", "no."]  # noqa: SLF001
    text, _ = v.take_source("и мне нужно сказать «нет». Он говорит")
    assert "этому" not in text and v._owed == 0  # noqa: SLF001 - nothing waits for the dropped words


def test_after_a_real_pause_all_the_pastor_said_goes_with_the_block_just_spoken(tmp_path):
    """Live 9SV 2026-11-19: the voice caught up and paused 6 s; the next block then showed the previous block's
    last English sentence (and "behind the pastor" read 10 s while the voice was 1-2 s behind)."""
    v = _voice_with_heard(
        [("to", 84.0), ("slow", 85.0), ("in", 85.5), ("running", 86.0), ("And", 88.0)], 89.0, tmp_path
    )
    text, end = v.take_until(87.0 - 1.0)  # the last phrase ended when 87 s of audio had been sent
    assert (text, end) == ("to slow in running", 86.0)
    assert [w for w, _ in v._heard] == ["And"]  # noqa: SLF001 - the next sentence waits for its own block


def test_phrase_end_pairs_with_the_sentence_the_pastor_ended_and_measures_the_delay(tmp_path):
    """Live 9SV 2026-11-19: in long stretches counting words slid the English a whole sentence behind the Russian and
    "behind the pastor" read 10 s while the voice was 1-3 s behind. The voice runs a steady few seconds behind and
    ends a phrase where he ended a sentence."""
    words = [("So", 50.0), ("he", 50.3), ("says,", 50.6), ("lay", 51.0), ("aside.", 51.5), ("He", 52.5), ("says", 52.8),
             ("secondly", 53.2), ("the", 53.6), ("sin.", 54.0), ("So", 56.0), ("now", 56.4)]  # fmt: skip
    v = _voice_with_heard(words, 56.5, tmp_path)  # 56.5 s of audio sent; usual delay 2.5 s → his sentence end at 54.0
    text, end = v.take_source("Он говорит: отложите. Во-вторых, грех.")  # too few words to count right
    assert text == "So he says, lay aside. He says secondly the sin." and end == 54.0
    assert v.lag_s == 2.5  # 56.5 - 54.0


def test_heard_word_times_never_run_ahead_of_the_audio_sent(tmp_path):
    """Replay 2026-11-22: GPT-Live's end_ms ran 6-20 % fast (395 s after 328 s of audio): side by side slid apart."""
    v = _voice_with_heard([], 328.0, tmp_path)

    class C:
        audio_t0 = 0.0

    v._hear(C, " grace to ", 395000)  # noqa: SLF001
    assert [e for _, e in v._heard] == [328.0, 328.0]  # noqa: SLF001
    v._hear(C, "you and ", 12000)  # noqa: SLF001 - early in a session end_ms is right and is kept
    assert v._heard[-1][1] == 12.0  # noqa: SLF001


def _play(out: StreamOut, n: int) -> int:
    """Take n speaker steps like StreamOut._run; returns how many silent frames were skipped."""
    skipped = 0
    for _ in range(n):
        f = out._next()  # noqa: SLF001
        if f is None:
            continue
        loud = bool(np.abs(f).max() > 1000)
        out._track(f, loud)  # noqa: SLF001
        skipped += out._shorten(loud)  # noqa: SLF001
    return skipped


def test_voice_plays_as_it_comes_even_with_voice_waiting():
    """2026-11-22 ("like the ChatGPT app"): pauses in GPT-Live's voice are its own pacing; never shortened just
    because some voice is waiting (it was shortened at 1.5 s waiting)."""
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, lambda p: None)
    loud = (np.ones(openai_voice.FRAME * 50) * 3000).astype(np.int16)
    for _ in range(3):
        out.write(loud)
        out.write(np.zeros(openai_voice.FRAME * 50, np.int16))  # 1 s pauses, 6 s waiting in all
    assert _play(out, 300) == 0


def test_after_a_hold_long_pauses_are_shortened_until_caught_up():
    held = [True]
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: held[0], lambda p: None)
    loud = (np.ones(openai_voice.FRAME * 50) * 3000).astype(np.int16)
    for _ in range(3):
        out.write(loud)
        out.write(np.zeros(openai_voice.FRAME * 50, np.int16))
    assert out._next() is None  # noqa: SLF001 - held (Pause / local voice finishing)
    held[0] = False
    skipped = _play(out, 300)
    assert skipped > 0 and out.waiting_s == 0  # pauses shortened while behind, every word played


def test_voice_waits_a_moment_so_late_pieces_do_not_cut_words():
    """Replay 2026-11-22: OpenAI's 100 ms pieces arrive up to 0.4 s apart; played at once, words got tiny holes."""
    out = StreamOut(lambda: [], lambda: 1.0, lambda: False, lambda: False, lambda p: None)
    piece = (np.ones(openai_voice.FRAME * 5) * 3000).astype(np.int16)  # 100 ms
    out.write(piece)
    assert out._next() is None  # noqa: SLF001 - 0.1 s is not enough to start
    out.write(piece)
    out.write(piece)
    assert out._next() is not None  # noqa: SLF001 - 0.3 s waiting: plays
    for _ in range(14):
        assert out._next() is not None  # noqa: SLF001 - the rest plays without a hole
    assert out._next() is None  # noqa: SLF001 - ran dry: waits for 0.3 s again
    out.write(piece)
    assert out._next() is None  # noqa: SLF001
    out._rx_t -= 1.0  # noqa: SLF001 - nothing more arrives (end of the service): the last piece is played
    assert out._next() is not None  # noqa: SLF001
