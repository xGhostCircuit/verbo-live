"""Paid AI only (owner 2026-11-20): "Free local AI as backup" off — nothing local is loaded or used.

TEST FIXTURES: fake session managers and a fake Claude client (from test_paid_cloud_chain). Nothing is sent to
OpenAI or Anthropic, nothing is charged; nothing here is a measurement of the real services (rule 4).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app
from churchtranslate.contracts import ThoughtTranslation
from churchtranslate.paid import chain as chain_mod
from churchtranslate.paid import keys
from churchtranslate.paid.bridge import PaidBridge
from churchtranslate.paid.chain import CloudChain
from churchtranslate.paid.cloud_hearing import _Conn, _Piece
from churchtranslate.paid.usage import Usage
from churchtranslate.settings.schema import AppSettings

from .test_paid_cloud_chain import KEY, FakeClaude

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


@pytest.fixture(autouse=True)
def file_secrets(monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")  # never the real Keychain in tests
    monkeypatch.setattr(chain_mod, "church_keywords", lambda _d="en-ru": ["fatherless", "Exodus"])


def paid_only_manager(
    now: list[float], direction: str = "en-ru", engine: Literal["openai_voice", "cloud_chain"] = "cloud_chain"
) -> Any:
    """A session with the local AI off: no transcriber, no local translator, no local numbering."""
    s = AppSettings()
    s.paid_ai.engine, s.paid_ai.monthly_limit_usd, s.paid_ai.local_backup = engine, 5.0, False
    records: list[tuple[float, float, str, str]] = []
    gaps: list[str] = []
    submitted: list[ThoughtTranslation] = []

    def cloud_source(a: float, b: float, text: str, provider: str, model: str) -> str:
        records.append((a, b, text, model))
        return f"seg-{len(records)}"

    return SimpleNamespace(
        settings=SimpleNamespace(settings=s), bus=SimpleNamespace(publish=lambda *a: None), speech=None,
        retiring=None, _audio_now=lambda: now[0], grouper=None, translation=None,
        session={"session_id": "s", "direction": direction, "paid_only": True},
        cloud_source=cloud_source, records=records, paid_gap=gaps.append, gaps=gaps, submitted=submitted,
        store=SimpleNamespace(upsert_translation=lambda t: None))  # fmt: skip


def test_the_backup_is_on_by_default_and_paid_only_needs_a_paid_engine(tmp_path):
    s = AppSettings()
    assert s.paid_ai.local_backup is True  # nothing changes for anyone until they turn it off
    sm: Any = SimpleNamespace(settings=SimpleNamespace(settings=s), session=None)
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    s.paid_ai.local_backup = False
    assert not b.paid_only()  # the free local AI is the engine: "backup off" means nothing
    s.paid_ai.engine = "openai_voice"
    assert b.paid_only()
    s.paid_ai.local_backup = True
    assert not b.paid_only()


def test_paid_only_refuses_to_start_with_a_clear_reason_instead_of_falling_back(tmp_path):
    sm = paid_only_manager([0.0], engine="openai_voice")
    sm.session = None
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    why = b.why_not_paid_only("en-ru", True) or ""
    assert "OpenAI API key" in why and "free local AI is off" in why and "is speaking" not in why
    keys.save("openai", KEY)
    assert "replaying a file is not possible" in (b.why_not_paid_only("en-ru", False) or "")
    sm.settings.settings.paid_ai.monthly_limit_usd = 0.0
    assert "spending limit" in (b.why_not_paid_only("en-ru", True) or "")
    sm.settings.settings.paid_ai.monthly_limit_usd = 5.0
    assert b.why_not_paid_only("en-ru", True) is None
    assert b.why_not_paid_only("ru-en", True) is None


def test_a_lost_connection_is_never_silent_when_there_is_no_backup(tmp_path):
    now = [65.0]
    sm = paid_only_manager(now, engine="openai_voice")
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    b.watch_gap("connecting")  # the first connection is not a gap (A keeps the start of the service)
    assert sm.gaps == []
    b.watch_gap("offline")
    assert len(sm.gaps) == 1 and "1:05" in sm.gaps[0] and "NOT being translated" in sm.gaps[0]
    now[0] = 70.0
    b.watch_gap("connecting")  # still reconnecting: no second warning
    assert len(sm.gaps) == 1 and b.status()["gap_from_s"] == 65.0
    now[0] = 125.0
    b.watch_gap("live")
    assert len(sm.gaps) == 2 and "from 1:05 to 2:05 was not translated" in sm.gaps[1]
    assert b.status()["paid_only"] is True and b.status()["gap_from_s"] is None


def test_with_the_backup_on_a_lost_connection_is_not_a_gap(tmp_path):
    sm = paid_only_manager([10.0])
    sm.session["paid_only"] = False  # the local AI is running and speaks at once
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    b.watch_gap("offline")
    assert sm.gaps == []


async def test_the_operator_cannot_switch_to_a_local_ai_that_is_not_running(tmp_path):
    sm = paid_only_manager([0.0], engine="openai_voice")
    b = PaidBridge(sm, usage=Usage(tmp_path / "u.json"))
    with pytest.raises(RuntimeError, match="free local AI is off"):
        await b.use("local")


async def test_option_b_without_the_local_ai_records_what_openai_heard_and_numbers_its_own_blocks(tmp_path):
    sm = paid_only_manager([10.0])
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    got: list[ThoughtTranslation] = []

    async def submit(t: ThoughtTranslation) -> None:
        got.append(t)

    c.service.submit = submit  # type: ignore[method-assign]
    await c._heard(1.0, 3.5, "God so loved the world.")  # noqa: SLF001
    await c._heard(4.0, 6.0, "Grace is not earned.")  # noqa: SLF001
    assert [(r[2], r[3]) for r in sm.records] == [("God so loved the world.", "gpt-live-transcribe"),
                                                   ("Grace is not earned.", "gpt-live-transcribe")]  # fmt: skip
    assert [t.sequence for t in got] == [1, 2]
    assert [t.source_segment_ids for t in got] == [["seg-1"], ["seg-2"]]
    assert c.service.bible is not None  # Bible verses still exact without the local translator


def test_option_b_russian_to_english_without_the_local_ai_has_its_english_bible(tmp_path):
    sm = paid_only_manager([0.0], direction="ru-en")
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    assert getattr(c.service, "english_bible", None) is not None


def test_a_paid_only_session_without_a_key_does_not_start_and_loads_no_local_model(monkeypatch):
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        r = client.patch("/api/settings", json={"paid_ai": {"engine": "openai_voice", "monthly_limit_usd": 5,
                                                            "local_backup": False}}, headers=H)  # fmt: skip
        assert r.status_code == 200
        assert client.get("/api/paid", headers=H).json()["status"]["paid_only"] is True
        r = client.post("/api/session/start", json={"source": "device"}, headers=H)
        assert r.status_code >= 400 and "free local AI is off" in r.text
        sessions = app.state.sessions
        assert sessions.session is None and not sessions._providers and not sessions._translators  # noqa: SLF001


def test_setup_and_models_need_no_recognition_or_translation_model_when_paid_only():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        parts = {p["role"] for p in client.get("/api/models/manager", headers=H).json()["readiness"]["parts"]}
        assert {"speech recognition", "translation"} <= parts  # the free local AI needs both
        client.patch("/api/settings", json={"paid_ai": {"engine": "cloud_chain", "local_backup": False}}, headers=H)
        parts = {p["role"] for p in client.get("/api/models/manager", headers=H).json()["readiness"]["parts"]}
        assert "speech recognition" not in parts and "translation" not in parts
        steps = {s["id"]: s for s in client.get("/api/setup", headers=H).json()["steps"]}
        if steps["models"]["state"] == "ok":
            assert "Paid AI only" in steps["models"]["detail"]


async def test_live_words_show_while_he_is_still_speaking_and_leave_when_the_line_is_final(tmp_path):
    """2026-12-19: with the backup off the screen stayed empty until a sentence was finished."""
    sm = paid_only_manager([10.0])
    shown: list[str] = []
    sm.cloud_live = shown.append
    c = CloudChain(sm, Usage(tmp_path / "u.json"), KEY, KEY, claude_client=FakeClaude())
    h = c.hearing

    async def submit(_t: ThoughtTranslation) -> None:
        return None

    c.service.submit = submit  # type: ignore[method-assign]

    async def events():
        kind = "conversation.item.input_audio_transcription."
        yield {"type": kind + "delta", "item_id": "a", "delta": " God"}
        yield {"type": kind + "delta", "item_id": "a", "delta": " is love"}
        yield {"type": "input_audio_buffer.committed", "item_id": "a"}
        yield {"type": kind + "delta", "item_id": "b", "delta": " Mercy"}  # the next piece starts before "a" is final
        yield {"type": kind + "completed", "item_id": "a", "transcript": "God is love."}

    class Ws:
        async def __aiter__(self):
            async for e in events():
                yield json.dumps(e)

    conn = _Conn(Ws(), 1)
    piece = _Piece(0, 1.0, 3.0, 0.0)
    h._pieces[0] = piece  # noqa: SLF001
    conn.commits.append(piece)
    updated = asyncio.get_running_loop().create_future()
    updated.set_result(None)
    await h._read(conn, updated)  # noqa: SLF001
    assert shown[:3] == ["God", "God is love", "God is love Mercy"]
    assert [r[2] for r in sm.records] == ["God is love."]  # only the finished text is saved
    assert shown[-1] == "Mercy"  # the finished line left the live words, the next one stays


def test_the_audio_clock_runs_without_the_local_recognizer():
    """2026-12-19: backup off, the clock stood at 0, so no piece was ever sent for writing: no words at all."""
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1"):
        sm = app.state.sessions
        assert sm.transcriber is None
        sm.ring.append(np.zeros(16000 * 3, np.float32))
        assert sm._audio_now() == pytest.approx(3.0)  # noqa: SLF001


def test_live_words_reach_the_screen_only_in_a_paid_only_session():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1"):
        sm = app.state.sessions
        sent: list[tuple[str, Any]] = []
        sm.bus = SimpleNamespace(publish=lambda kind, data: sent.append((kind, data)))
        sm.session = {"session_id": "s", "paid_only": False}
        sm.cloud_live("God is")  # the local recognizer shows its own live words
        assert sent == []
        sm.session["paid_only"] = True
        sm.cloud_live("God is")
        assert sent[0][0] == "transcript.delta" and [w.text for w in sent[0][1].provisional] == ["God", "is"]
        sm.session = None
