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
