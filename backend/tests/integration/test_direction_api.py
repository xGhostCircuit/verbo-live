"""Settings → Languages & direction (P12 §6): English → Russian or Russian → English.

ASR and translator are TEST FIXTURES here (ScriptedAsr with a Russian script over the synthetic fixture audio).
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app
from tests.conftest import FIXTURES, FakeTranslator, ScriptedAsr

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}
FIXTURE = FIXTURES / "synthetic_sermon_16k.wav"
RU = "Братья и сестры, доброе утро! Откройте Евреям гл. 2, ст. 10. Христос пришел ради нас. Разве это не благодать?"


@pytest.fixture
def client():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def _wait_end(client, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if client.get("/api/session", headers=H).json()["session"] is None:
            return
        time.sleep(0.05)
    raise TimeoutError


def _fake_asr(client, text):
    sessions = client.app.state.sessions
    script = [(w, 0.3 + i * 0.32, 0.3 + i * 0.32 + 0.28) for i, w in enumerate(text.split())]

    async def fake_provider(_p, _m):
        return ScriptedAsr(script, lambda: sessions.transcriber._buf_offset_s)  # noqa: SLF001

    translator = EnglishFake()

    async def fake_translator(_m):
        return translator

    sessions.get_provider = fake_provider
    sessions.get_translator = fake_translator
    sessions.fake_translator = translator
    return sessions


class EnglishFake(FakeTranslator):
    """TEST FIXTURE — not a real translator: answers with a marked English placeholder."""

    async def complete(self, messages, max_tokens=512):
        c = await super().complete(messages, max_tokens)
        n = len(messages[-1]["content"].rsplit("CURRENT segment to translate:\n", 1)[-1].split())
        c.text = f"English placeholder for {n} Russian words."
        return c


def test_english_to_russian_stays_the_default(client):
    s = client.get("/api/settings", headers=H).json()["settings"]
    assert s["languages"]["direction"] == "en-ru"
    d = client.get("/api/languages", headers=H).json()
    assert d["current"] == "en-ru"
    by_id = {x["id"]: x for x in d["directions"]}
    assert by_id["en-ru"]["status"] == "ready" and all(p["built"] for p in by_id["en-ru"]["parts"])
    ru_en = by_id["ru-en"]
    assert ru_en["status"] == "ready"  # all parts built (RE1–RE11)
    built = {p["id"] for p in ru_en["parts"] if p["built"]}
    assert built == {"speech_recognition", "translation", "verification", "bible", "glossary", "voice", "phones"}


def test_unknown_direction_is_refused(client):
    assert client.patch("/api/settings", json={"languages": {"direction": "fr-en"}}, headers=H).status_code == 422


def test_russian_to_english_session_translates_to_english_and_reaches_phones(client):
    sessions = _fake_asr(client, RU)
    sent_to_phones = []
    sessions.listeners.translation = sent_to_phones.append
    r = client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)
    assert r.status_code == 200 and r.json()["settings"]["languages"]["direction"] == "ru-en"
    r = client.post("/api/session/start", json={"name": "Русская проповедь", "source": "file",
                                                 "file_path": str(FIXTURE), "realtime": False}, headers=H)  # fmt: skip
    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["direction"], info["source_language"], info["target_language"]) == ("ru-en", "ru", "en")
    assert sessions.transcriber.s.language == "ru"
    assert sessions.transcriber.s.prompt_for_language().startswith("Проповедь")
    assert type(sessions.translation).__name__ == "RuEnTranslationService"
    assert type(sessions.grouper).__name__ == "RuAdaptiveGrouper"  # Russian adaptive timing (RE8)
    _wait_end(client)
    segs = client.get(f"/api/sessions/{info['session_id']}/segments", headers=H).json()["segments"]
    assert " ".join(s["verbatim_text"] for s in segs) == RU  # every Russian word, once, in order
    tr = client.get(f"/api/sessions/{info['session_id']}/translations", headers=H).json()["translations"]
    assert tr and all(t["status"] == "translated" for t in tr)
    assert all((t["source_language"], t["target_language"]) == ("ru", "en") for t in tr)
    assert " ".join(t["en_text"] for t in tr) == RU  # coverage: every Russian sentence in exactly one thought
    assert all(t["ru_text"].startswith("English placeholder") for t in tr)
    prompts = sessions.fake_translator.calls
    translate = [m for m in prompts if "interpreter" in m[0]["content"]]
    assert translate and all("from Russian into English" in m[0]["content"] for m in translate)
    assert all("Russian-to-English" in m[0]["content"] for m in prompts if "reviewer" in m[0]["content"])
    assert [t.thought_id for t in sent_to_phones] == [t["thought_id"] for t in tr if t["status"] != "pending"] or {
        t.thought_id for t in sent_to_phones
    } == {t["thought_id"] for t in tr}  # English phone page (RE7)
    assert sessions.speech is None  # voice is off in this test (the English voice: test_voices_en.py)


def test_direction_cannot_change_during_a_live_session(client):
    _fake_asr(client, RU)
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)
    r = client.post("/api/session/start", json={"source": "file", "file_path": str(FIXTURE), "realtime": True},
                    headers=H)  # fmt: skip
    assert r.status_code == 200, r.text
    try:
        r = client.patch("/api/settings", json={"languages": {"direction": "en-ru"}}, headers=H)
        assert r.status_code == 409 and "live session" in r.json()["detail"]
        same = client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)
        assert same.status_code == 200  # saving the same value is fine
    finally:
        client.post("/api/session/stop", headers=H)
    assert client.patch("/api/settings", json={"languages": {"direction": "en-ru"}}, headers=H).status_code == 200


def test_setup_checklist_follows_the_direction(client, monkeypatch):
    import churchtranslate.engine as engine_mod  # noqa: PLC0415
    from churchtranslate.tts.engines import ToneEngine  # noqa: PLC0415
    from churchtranslate.tts.player import ClockPlayer  # noqa: PLC0415

    monkeypatch.setattr(engine_mod, "build_engine_en", lambda v: ToneEngine(v.id))  # TEST FIXTURE: no real voice
    client.app.state.sessions.make_player = lambda _idx: ClockPlayer()
    steps = {s["id"]: s for s in client.get("/api/setup", headers=H).json()["steps"]}
    assert steps["translation"]["title"] == "Russian translation"  # English → Russian: unchanged
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)
    steps = {s["id"]: s for s in client.get("/api/setup", headers=H).json()["steps"]}
    assert steps["translation"]["title"] == "English translation"
    assert steps["translation"]["state"] == "ok" and steps["translation"]["required"]  # built in step RE2
    assert steps["voice"]["title"] == "English voice" and steps["voice"]["state"] == "optional"  # built in RE6
    client.patch("/api/settings", json={"speech": {"enabled": True}}, headers=H)
    steps = {s["id"]: s for s in client.get("/api/setup", headers=H).json()["steps"]}
    assert steps["voice"]["state"] == "ok"


def test_english_bible_import_api_is_guarded_and_refuses_incomplete_files(client):
    """Step RE4: ESV status / import / remove. Uploads here are SYNTHETIC files (the ESV is not in the repository)."""
    assert client.get("/api/bible/english").status_code == 401  # operator token required
    st = client.get("/api/bible/english", headers=H).json()
    assert st["esv_imported"] is False and set(st["editions"]) == {"esv", "kjv"}
    bad = client.post("/api/bible/english/import?filename=notes.docx", content=b"x", headers=H)
    assert bad.status_code == 400
    part = b"GEN 1:1 In the beginning God created the heaven and the earth.\n"
    r = client.post("/api/bible/english/import?filename=part_vpl.txt", content=part, headers=H)
    assert r.status_code == 400 and "complete Bible" in r.json()["detail"]
    assert client.get("/api/bible/english", headers=H).json()["esv_imported"] is False  # nothing half-imported
    s = client.patch("/api/settings", json={"languages": {"english_bible": "kjv"}}, headers=H).json()["settings"]
    assert s["languages"]["english_bible"] == "kjv"
    assert client.delete("/api/bible/english/esv", headers=H).json()["esv_imported"] is False


def test_glossary_api_keeps_the_two_directions_apart(client):
    """Step RE5: ?direction=ru-en is the Russian → English glossary; without it, English → Russian as before."""
    en = client.get("/api/glossary", headers=H).json()
    ru = client.get("/api/glossary?direction=ru-en", headers=H).json()
    assert en["terms"][0].keys() == ru["terms"][0].keys() and len(en["terms"]) != len(ru["terms"])
    assert any(t["ru"] == "Благодать" and t["en"] == "grace" for t in ru["terms"])
    body = {"en": "the vine", "ru": "Лоза", "alternatives": [{"en": "grapevine", "when": "the plant itself"}]}
    r = client.post("/api/glossary?direction=ru-en", json=body, headers=H)
    assert r.status_code == 200 and r.json()["term"]["alternatives"] == [
        {"en": "grapevine", "when": "the plant itself"}
    ]
    assert client.get("/api/glossary", headers=H).json()["terms"] == en["terms"]  # English → Russian unchanged
    bad = client.post("/api/glossary?direction=ru-en", json={**body, "alternatives": [{"ru": "x", "when": "y"}]},
                      headers=H)  # fmt: skip
    assert bad.status_code == 422
    t = client.get("/api/glossary/test", params={"text": "Святым Духом и лозой", "direction": "ru-en"}, headers=H)
    assert {x["ru"] for x in t.json()["terms"]} == {"Святой Дух", "Лоза"} and "«Лоза» = the vine" in t.json()["prompt"]
    hist = client.get("/api/glossary/history?direction=ru-en", headers=H).json()["versions"]
    assert [v["action"] for v in hist] == ["add", "seed"]
    csv = client.get("/api/glossary/export.csv?direction=ru-en", headers=H)
    assert "glossary_ru_en.csv" in csv.headers["content-disposition"] and "Лоза,the vine" in csv.text
    assert client.get("/api/glossary/test?text=grace", headers=H).json()["terms"][0]["ru"] == "благодать"


def test_a_voice_that_cannot_load_after_a_direction_change_is_logged(client, caplog):
    """Saving the direction never waits for the voice; if that background load fails, the reason is logged (and the
    session start, which loads the voice again, shows it to the operator)."""
    sessions = client.app.state.sessions

    async def broken() -> None:
        raise RuntimeError("voice model missing")

    sessions.ensure_speech = broken
    with caplog.at_level("WARNING"):
        assert client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H).status_code == 200
        for _ in range(50):
            if "voice model missing" in caplog.text:
                break
            time.sleep(0.05)
    assert "could not be prepared: voice model missing" in caplog.text


def test_stop_session_finishes_what_the_pastor_already_said(client, monkeypatch):
    """Owner, live 2026-11-18: "when I click stop session it stops translation immediately, not letting it finish".
    Stop in the middle of a real-time session: every word already heard is translated and handed to the voice.
    TEST FIXTURES: ScriptedAsr, EnglishFake translator, ToneEngine voice, silent clock (no sound)."""
    import churchtranslate.engine as engine_mod  # noqa: PLC0415
    from churchtranslate.tts.engines import ToneEngine  # noqa: PLC0415
    from churchtranslate.tts.player import ClockPlayer  # noqa: PLC0415

    monkeypatch.setattr(engine_mod, "build_engine_en", lambda v: ToneEngine(v.id))
    sessions = _fake_asr(client, RU)
    sessions.make_player = lambda _idx: ClockPlayer()
    spoken: list[tuple[str, str]] = []
    orig = sessions.listeners.speech

    async def spy(seg, audio, sr):
        spoken.append((seg.thought_id, seg.status.value))
        await orig(seg, audio, sr)

    sessions.listeners.speech = spy
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}, "speech": {"enabled": True}}, headers=H)
    r = client.post("/api/session/start", json={"source": "file", "file_path": str(FIXTURE), "realtime": True},
                    headers=H)  # fmt: skip
    sid = r.json()["session_id"]
    for _ in range(200):  # the pastor has said a few sentences
        if sessions.transcriber and len(sessions.transcriber.stab.committed) >= 8:
            break
        time.sleep(0.05)
    assert client.post("/api/session/stop", headers=H).status_code == 200
    segs = client.get(f"/api/sessions/{sid}/segments", headers=H).json()["segments"]
    tr = client.get(f"/api/sessions/{sid}/translations", headers=H).json()["translations"]
    heard = " ".join(s["verbatim_text"] for s in segs)
    assert heard and RU.startswith(heard.split()[0])
    assert " ".join(t["en_text"] for t in tr) == heard  # every word heard before Stop is in a translation
    assert all(t["status"] == "translated" for t in tr)
    for _ in range(300):  # the voice keeps going after Stop until it has said everything
        done = {tid for tid, st in spoken if st == "spoken"}
        if done >= {t["thought_id"] for t in tr}:
            break
        time.sleep(0.05)
    assert {tid for tid, st in spoken if st == "spoken"} >= {t["thought_id"] for t in tr}
    assert not [x for x in spoken if x[1] in ("not_spoken", "interrupted")]
