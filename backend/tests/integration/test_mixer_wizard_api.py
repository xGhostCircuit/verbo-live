"""Mixer wizard API (step 15): solo/monitor, and the speech recognition check (steps 9-10).

Recognition is a TEST FIXTURE here (a fake that returns a fixed sentence); the audio is the synthetic fixture."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app
from churchtranslate.asr.base import RecognizedWord
from tests.conftest import FIXTURES
from tests.unit.test_audio_advanced import FakeStream

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}
FIXTURE = FIXTURES / "synthetic_sermon_16k.wav"


class FixedAsr:
    """TEST FIXTURE — not a real recognizer."""

    def __init__(self, text: str) -> None:
        self.text, self.heard = text, 0

    def transcribe(self, audio: np.ndarray, prompt: str | None) -> list[RecognizedWord]:
        self.heard = len(audio)
        return [RecognizedWord(w, i * 0.3, i * 0.3 + 0.25, 0.9) for i, w in enumerate(self.text.split())]


@pytest.fixture
def client():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def _fake(client, text):
    asr = FixedAsr(text)

    async def provider(_p, _m):
        return asr

    client.app.state.sessions.get_provider = provider
    return asr


def test_recognition_check_needs_an_input(client):
    _fake(client, "hello")
    r = client.post("/api/audio/test-recognition", headers=H, json={"seconds": 3})
    assert r.status_code == 409


def test_recognition_check_hears_the_input_and_checks_the_language(client):
    asr = _fake(client, "Brothers and sisters, good morning")
    client.portal.call(client.app.state.engine.start_file, FIXTURE, True)
    r = client.post("/api/audio/test-recognition", headers=H, json={"seconds": 3})
    assert r.status_code == 200, r.text
    out = r.json()
    assert asr.heard == 3 * 16000
    assert out["language"] == "en" and out["in_expected_language"] is True
    assert out["text"] == "Brothers and sisters, good morning"
    assert client.app.state.engine.sinks == []  # the check leaves nothing attached


def test_recognition_check_says_when_the_language_is_wrong(client):
    _fake(client, "Братья и сестры, доброе утро")  # Russian heard while English → Russian is chosen
    client.portal.call(client.app.state.engine.start_file, FIXTURE, True)
    out = client.post("/api/audio/test-recognition", headers=H, json={"seconds": 3}).json()
    assert out["in_expected_language"] is False


def test_listen_and_stop_listening(client, monkeypatch):
    monkeypatch.setattr("churchtranslate.audio.listen._open_stream", FakeStream)
    assert client.post("/api/audio/listen", headers=H, json={"channel": 0}).status_code == 409
    client.portal.call(client.app.state.engine.start_file, FIXTURE, True)
    assert client.post("/api/audio/listen", headers=H, json={"channel": 7}).status_code == 422
    r = client.post("/api/audio/listen", headers=H, json={"channel": None})
    assert r.json()["listening"] == {"channel": None, "volume": 1.0}
    assert client.post("/api/audio/listen/stop", headers=H, json={}).json()["listening"] is None
