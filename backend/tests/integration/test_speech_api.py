"""Russian voice API (step 9). Uses the ToneEngine/ClockPlayer test fixtures: no real voice, no sound."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import churchtranslate.engine as engine_mod
from churchtranslate.api.app import create_app
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    app = create_app(token=TOKEN, start_background=False)
    app.state.sessions.make_player = lambda _idx: ClockPlayer()
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_voice_catalog_lists_every_voice_with_license(client):
    r = client.get("/api/speech/voices", headers=H).json()
    assert r["auto"] == "silero-xenia"
    ids = {v["id"] for v in r["voices"]}
    assert {"silero-xenia", "piper-ruslan", "qwen-ryan", "macos-milena"} <= ids
    assert all(v["license"] for v in r["voices"])
    assert client.get("/api/speech/voices").status_code == 401


def test_voice_is_off_until_enabled_then_controls_work(client):
    assert client.get("/api/speech/status", headers=H).json()["state"] == "off"
    assert client.post("/api/speech/pause", headers=H).status_code == 409
    s = client.patch("/api/settings", json={"speech": {"enabled": True, "voice": "piper-ruslan"}}, headers=H)
    assert s.status_code == 200
    st = client.get("/api/speech/status", headers=H).json()
    assert st["state"] == "ready" and st["voice"] == "piper-ruslan"
    assert client.post("/api/speech/pause", headers=H).json()["paused"] is True
    assert client.post("/api/speech/resume", headers=H).json()["paused"] is False
    assert client.post("/api/speech/mute", headers=H).json()["muted"] is True
    client.patch("/api/settings", json={"speech": {"enabled": False}}, headers=H)
    assert client.get("/api/speech/status", headers=H).json()["state"] == "off"


def test_the_top_bar_can_tell_a_mute_by_hand_from_a_mute_by_a_song(client):
    # owner 2026-12-20: "Muted by you" / "Muted: song"
    sm = client.app.state.sessions
    status = lambda: client.get("/api/speech/status", headers=H).json()  # noqa: E731
    assert status()["muted_by_hand"] is False
    client.post("/api/speech/mute", headers=H)
    assert status()["muted_by_hand"] is True and status()["auto_muted"] is False
    client.post("/api/speech/unmute", headers=H)
    sm.set_mute_all(True, auto=True)
    assert status()["muted_by_hand"] is False and status()["auto_muted"] is True
    sm.set_mute_all(False)


def test_mute_all_works_before_the_voice_starts_and_carries_into_it(client):
    # owner 2026-12-06: the Mute all button sits next to Start session too
    client.patch("/api/settings", json={"speech": {"enabled": False}}, headers=H)
    assert client.post("/api/speech/mute", headers=H).json()["muted"] is True  # no voice yet: no 409
    assert client.app.state.sessions.listeners.muted() is True  # phones follow the same switch
    client.patch("/api/settings", json={"speech": {"enabled": True, "voice": "piper-ruslan"}}, headers=H)
    st = client.get("/api/speech/status", headers=H).json()
    assert st["state"] == "ready" and st["muted"] is True  # the new voice starts muted
    assert client.post("/api/speech/unmute", headers=H).json()["muted"] is False
    assert client.app.state.sessions.listeners.muted() is False


def test_preview_returns_audio_for_the_browser(client):
    r = client.post("/api/speech/preview", json={"voice": "silero-baya", "text": "Проверка, глава 3."}, headers=H)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert client.post("/api/speech/preview", json={"voice": "nope"}, headers=H).status_code == 404


def test_expressive_style_measures_the_pastor_and_plans_the_voice(client):
    """SessionManager wiring: session audio ring -> prosody thread -> plan. SYNTHETIC tones stand in for speech."""
    import asyncio  # noqa: PLC0415

    from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation, TranscriptWord  # noqa: PLC0415
    from tests.unit.test_prosody import synthetic_sentence  # noqa: PLC0415

    r = client.patch("/api/settings", json={"speech": {"enabled": True, "style": "expressive"}}, headers=H)
    assert r.status_code == 200
    assert client.get("/api/settings", headers=H).json()["settings"]["speech"]["style"] == "expressive"
    sm = client.app.state.sessions
    audio, words = synthetic_sentence(stress_at=2)  # "never" louder and higher

    async def go():
        sm.ring.append(audio)
        seg = FinalTranscriptSegment(session_id="s", sequence=0, start_s=0.0, end_s=words[-1][2],
                                     verbatim_text="God will never leave his people alone.",
                                     readable_text="God will never leave his people alone.",
                                     words=[TranscriptWord(text=w, start_s=a, end_s=b) for w, a, b in words],
                                     asr_provider="t", asr_model="t")  # fmt: skip
        sm._analyze(seg)  # noqa: SLF001
        # wait for the analysis itself (a busy test machine can take > 1 s); in a live session translation gives it
        # that time, and the planner's own 1 s limit is unchanged
        await asyncio.wait_for(asyncio.shield(sm.prosody[seg.segment_id]), 30)
        t = ThoughtTranslation(session_id="s", sequence=0, source_segment_ids=[seg.segment_id], start_s=0,
                               end_s=seg.end_s, en_text=seg.verbatim_text)  # fmt: skip
        return await sm._plan(t, "Бог никогда не оставит свой народ.", False)  # noqa: SLF001

    plan = asyncio.run(go())
    assert [s.ru for s in plan.stress] == ["никогда"] and plan.text == "Бог никогда не оставит свой народ."


def test_a_song_mutes_by_itself_and_speech_unmutes_but_the_operator_wins(client):
    """Owner 2026-12-20. Song starts/ends are called directly here (no audio, no classifier)."""
    sm = client.app.state.sessions
    sm._song = object()  # a session with the song classifier running  # noqa: SLF001
    song = sm._song_changed  # noqa: SLF001

    def muted():
        st = client.get("/api/speech/status", headers=H).json()
        return st["muted"], st["auto_muted"], sm.listeners.muted()

    song(True, {})
    assert muted() == (False, False, False)  # off by default: only a hint, as before
    song(False, {})
    client.patch("/api/settings", json={"audio_processing": {"song_auto_mute": True}}, headers=H)
    song(True, {})
    assert muted() == (True, True, True)
    song(False, {})
    assert muted() == (False, False, False)
    # the operator unmutes during a song: this song stays audible, the next one is muted again
    song(True, {})
    client.post("/api/speech/unmute", headers=H)
    assert muted() == (False, False, False)
    song(False, {})
    song(True, {})
    assert muted()[0] is True
    song(False, {})
    # the operator's own mute is never taken off by speech
    client.post("/api/speech/mute", headers=H)
    song(True, {})
    song(False, {})
    assert muted() == (True, False, True)
    client.post("/api/speech/unmute", headers=H)
    # the session ends during a song: the next session does not start muted, and the ending voice stays silent
    song(True, {})
    sm._song = None  # noqa: SLF001
    sm._stop_song_hint()  # noqa: SLF001
    assert (sm.mute_all, sm.auto_muted) == (False, False)
    song(True, {})  # a late message from the classifier
    assert sm.mute_all is False


def test_before_a_song_mutes_the_last_words_are_finished_and_sung_words_are_not(client, monkeypatch):
    """Owner 2026-12-20: "it needs to finish, then pause" (live: the end of a prayer and «Аминь» were cut off).
    SYNTHETIC tones stand in for the voice; the song start is called directly."""
    import asyncio  # noqa: PLC0415

    from churchtranslate.contracts import ThoughtTranslation, TranslationStatus  # noqa: PLC0415

    monkeypatch.setattr(engine_mod, "SONG_FINISH_MIN_S", 0.3)
    changes = {"speech": {"enabled": True}, "audio_processing": {"song_auto_mute": True},
               "recording": {"save_transcripts": False}}  # no saved session here  # fmt: skip
    assert client.patch("/api/settings", json=changes, headers=H).status_code == 200
    sm = client.app.state.sessions
    sm._song = object()  # noqa: SLF001
    sm.speech.audio_now = lambda: 100.0

    def said(i, start, ru):
        return ThoughtTranslation(thought_id=f"t{i}", session_id="s", sequence=i, source_segment_ids=[], start_s=start,
                                  end_s=start + 1, en_text="x", ru_text=ru, source_language="en",
                                  target_language="ru", status=TranslationStatus.TRANSLATED)  # fmt: skip

    async def service():
        sp = sm.speech
        await sp.submit(said(1, 90.0, "Во имя Иисуса."))
        sm._song_changed(True, {})  # noqa: SLF001
        assert not sm.mute_all  # not cut off
        await sp.submit(said(2, 95.0, "Аминь."))  # its translation came after the song was heard
        await sp.submit(said(3, 98.0, "Слова песни."))
        await sp.idle(10)
        for _ in range(100):
            if sm.mute_all:
                break
            await asyncio.sleep(0.05)
        heard = {i: sp.items[f"t{i}"].seg.muted for i in (1, 2, 3)}
        first = (sm.mute_all, sm.auto_muted, sp.mute_from, sm.listeners.mute_from)
        sm._song_changed(False, {})  # noqa: SLF001
        after = sm.mute_all
        sm._song_changed(True, {})  # noqa: SLF001
        sm._song_changed(False, {})  # speaking again at once: never muted  # noqa: SLF001
        await asyncio.sleep(0.6)
        again = (sm.mute_all, sp.mute_from)
        sm._song_changed(True, {})  # noqa: SLF001
        sm.set_mute_all(True)  # the operator's own button while it finishes: silent now, and it stays
        await asyncio.sleep(0.6)
        sm._song_changed(False, {})  # noqa: SLF001
        return heard, first, after, again, (sm.mute_all, sm.auto_muted)

    heard, first, after, again, manual = client.portal.call(service)
    assert heard == {1: False, 2: False, 3: True}
    assert first == (True, True, None, None)
    assert after is False and again == (False, None) and manual == (True, False)
