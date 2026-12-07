"""Paid AI is the main translation; the free local AI is only its backup (owner 2026-12-07).

TEST FIXTURES: a fake local translator, a tone voice and a silent WAV; paid AI is never connected (its start/stop are
replaced). Nothing is sent to OpenAI or Anthropic and nothing here is a measurement (rule 4).
"""

from __future__ import annotations

import wave
from typing import Any

import pytest
from fastapi.testclient import TestClient

import churchtranslate.engine as engine_mod
from churchtranslate.api.app import create_app
from churchtranslate.paid import chain as chain_mod
from churchtranslate.paid import keys
from churchtranslate.translation.providers import TranslatorError
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer
from tests.conftest import FakeTranslator, ScriptedAsr

from .test_paid_cloud_chain import KEY

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


@pytest.fixture(autouse=True)
def file_secrets(monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")  # never the real Keychain in tests
    monkeypatch.setattr(chain_mod, "church_keywords", lambda _d="en-ru": ["fatherless"])


async def _asr() -> Any:
    return ScriptedAsr([], lambda: 0.0)


def silent_wav(path) -> str:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000 * 3)
    return str(path)


def precision_app(monkeypatch) -> Any:
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    keys.save("openai", KEY)
    keys.save("anthropic", KEY)
    app = create_app(token=TOKEN, start_background=False)
    sessions = app.state.sessions
    sessions.make_player = lambda _idx: ClockPlayer()
    started: list[str] = []
    sessions.paid.start = started.append  # paid AI is never connected in tests
    sessions.paid.started = started
    return app


def test_precision_starts_without_the_local_backup_and_says_so(monkeypatch, tmp_path):
    app = precision_app(monkeypatch)
    sessions = app.state.sessions

    async def missing(_model: str) -> Any:
        raise TranslatorError("The llama.cpp translation engine is not downloaded yet (Models page).")

    monkeypatch.setattr(sessions, "get_translator", missing)
    monkeypatch.setattr(sessions, "get_provider", lambda _p, _m: _asr())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.patch("/api/settings", json={"paid_ai": {"engine": "cloud_chain", "monthly_limit_usd": 5}}, headers=H)
        r = client.post("/api/session/start", headers=H,
                        json={"name": "t", "source": "file", "file_path": silent_wav(tmp_path / "s.wav"),
                              "realtime": True})  # fmt: skip
        assert r.status_code == 200, r.text  # before: 409 "not downloaded yet" and no service at all
        assert r.json()["paid_only"] is True and sessions.paid.started
        assert "local backup is not ready" in (sessions.paid.note or "")
        errs = sessions.store.errors(r.json()["session_id"]) if hasattr(sessions.store, "errors") else None
        assert errs is None or any("local backup not ready" in str(e) for e in errs)
        client.post("/api/session/stop", headers=H)


def test_without_paid_ai_a_missing_local_model_still_refuses_clearly(monkeypatch, tmp_path):
    app = precision_app(monkeypatch)
    sessions = app.state.sessions

    async def missing(_model: str) -> Any:
        raise TranslatorError("The llama.cpp translation engine is not downloaded yet (Models page).")

    monkeypatch.setattr(sessions, "get_translator", missing)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.patch("/api/settings", json={"paid_ai": {"engine": "local"}}, headers=H)
        r = client.post("/api/session/start", headers=H,
                        json={"name": "t", "source": "file", "file_path": silent_wav(tmp_path / "s.wav"),
                              "realtime": True})  # fmt: skip
        assert r.status_code == 409 and "not downloaded yet" in r.text


@pytest.mark.parametrize(("paid_was_live", "expected"), [(True, engine_mod.STOP_BACKUP_WAIT_S), (False, 300.0)])
def test_stop_does_not_wait_for_the_unspoken_backup_when_paid_ai_spoke(monkeypatch, tmp_path, paid_was_live, expected):
    """When Precision / Instant spoke, the local translations are an unspoken backup: Stop gives them a moment only.
    The free local AI on its own still finishes and saves everything (300 s)."""
    app = precision_app(monkeypatch)
    sessions = app.state.sessions
    waits: list[float] = []

    async def paid_stop() -> None:
        sessions.paid.ended_live = paid_was_live

    async def fake_provider(_p: str, _m: str) -> Any:
        return ScriptedAsr([], lambda: 0.0)

    async def fake_translator(_m: str) -> Any:
        return FakeTranslator()

    sessions.get_provider, sessions.get_translator = fake_provider, fake_translator

    with TestClient(app, base_url="http://127.0.0.1") as client:
        r = client.post("/api/session/start", headers=H,
                        json={"name": "t", "source": "file", "file_path": silent_wav(tmp_path / "s.wav"),
                              "realtime": True})  # fmt: skip
        assert r.status_code == 200, r.text
        svc = sessions.translation
        assert svc is not None
        real_drain = svc.drain

        async def drain(timeout_s: float = 300.0) -> None:
            waits.append(timeout_s)
            await real_drain(timeout_s)

        svc.drain = drain
        sessions.paid.stop = paid_stop
        client.post("/api/session/stop", headers=H)
    assert waits == [expected]
