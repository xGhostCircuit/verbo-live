"""English voice for Russian → English (step RE6). Engines here are TEST FIXTURES (ToneEngine/ClockPlayer):
no real voice, no sound. Real voices are measured in BENCHMARKS.md RE6 and in the opt-in model test below."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import churchtranslate.engine as engine_mod
from churchtranslate.api.app import create_app
from churchtranslate.contracts import SpeechStatus, ThoughtTranslation, TranslationStatus
from churchtranslate.settings.schema import SpeechSettings
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer
from churchtranslate.tts.service import SpeechService
from churchtranslate.tts.voices import VOICES, default_voice
from churchtranslate.tts.voices_en import (
    ENGLISH_VOICES,
    PIPER_EN_SHA256,
    default_voice_en,
    fallback_for_en,
    normalize_en,
    resolve_voice_en,
)

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


def test_english_catalog_has_male_and_female_voices_with_licenses_and_measurements():
    genders = {v.gender for v in ENGLISH_VOICES if v.engine != "macos"}
    assert genders == {"male", "female"}
    assert all(v.language == "en" and v.license and v.measured.get("wer") is not None for v in ENGLISH_VOICES)
    for v in ENGLISH_VOICES:  # every Piper file is pinned by checksum
        if v.engine == "piper":
            assert {(v.params["file"], "onnx"), (v.params["file"], "onnx.json")} <= set(PIPER_EN_SHA256)
    # a computer without the Mac graphics chip still has English voices (Piper)
    assert any("windows" in v.platforms for v in ENGLISH_VOICES if v.gender == "female")
    assert any("windows" in v.platforms for v in ENGLISH_VOICES if v.gender == "male")


def test_russian_voice_catalog_is_unchanged():
    assert all(v.language == "ru" for v in VOICES)
    assert default_voice().id == "silero-xenia"
    assert not {v.id for v in VOICES} & {v.id for v in ENGLISH_VOICES}


def test_owner_order_michael_default_then_george_and_heart():
    top = [v.id for v in sorted(ENGLISH_VOICES, key=lambda v: v.rank)][:3]
    assert top == ["kokoro-am_michael", "kokoro-bm_george", "kokoro-af_heart"]  # owner pick, 2026-11-13
    assert default_voice_en().id == "kokoro-am_michael"


def test_backup_voice_is_a_reliable_english_voice_of_the_same_gender():
    for v in ENGLISH_VOICES:
        b = fallback_for_en(v)
        if v.engine == "mlx":
            assert b is not None and b.engine == "piper" and b.gender == v.gender and b.language == "en"
        else:
            assert b is None
    with pytest.raises(KeyError):
        resolve_voice_en("silero-xenia")  # a Russian voice is never used for English
    assert resolve_voice_en("auto") == default_voice_en()


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("This is Isaiah 53:5.", "This is Isaiah 53, verse 5."),
        ("Read Hebrews 5:8-9 with me.", "Read Hebrews 5, verses 8 to 9 with me."),
        ("Behold, says the LORD.", "Behold, says the Lord."),
        ("his development [went] toward obedience", "his development went toward obedience"),  # real (RE5 clip)
        ("He was 33 years old, in the year 1030.", "He was 33 years old, in the year 1030."),  # numbers kept
        # owner, live 2026-11-18: "needed to say Second Thessalonians" / "1st Chronicles"
        ("2 Thessalonians 1:9.", "Second Thessalonians 1, verse 9."),
        ("James 1:13, not 1 Chronicles 13.", "James 1, verse 13, not First Chronicles 13."),
        ("In 1 John 1:9 and John 3:16", "In First John 1, verse 9 and John 3, verse 16"),
        ("3 John 4 and 2nd Peter", "Third John 4 and Second Peter"),
        ("In verse 2 Peter says no.", "In verse 2 Peter says no."),  # a verse number, not a book
        ("He had 2 sons, Peter and John.", "He had 2 sons, Peter and John."),
    ],
)
def test_english_text_for_speech_changes_only_how_things_are_read(text, spoken):
    assert normalize_en(text) == spoken


def _thought(text: str | None, status: TranslationStatus = TranslationStatus.TRANSLATED) -> ThoughtTranslation:
    return ThoughtTranslation(session_id="s", sequence=0, source_segment_ids=["x"], start_s=0, end_s=1,
                              en_text="Бог есть любовь.", ru_text=text, status=status,
                              source_language="ru", target_language="en")  # fmt: skip


async def test_speech_service_speaks_english_with_english_text_preparation():
    out = []

    async def emit(seg):
        out.append(seg.model_copy())

    svc = SpeechService(ToneEngine("kokoro-af_heart"), SpeechSettings(enabled=True), emit, ClockPlayer(),
                        normalize=normalize_en, target_name="English", source_name="Russian")  # fmt: skip
    await svc.start()
    await svc.submit(_thought("Romans 5:14 says the LORD is good."))
    await svc.idle(5)
    await svc.close()
    assert out[0].spoken_text == "Romans 5, verse 14 says the Lord is good."
    assert out[-1].status == SpeechStatus.SPOKEN

    out.clear()
    svc2 = SpeechService(ToneEngine("t"), SpeechSettings(enabled=True), emit, ClockPlayer(),
                         normalize=normalize_en, target_name="English", source_name="Russian")  # fmt: skip
    await svc2.submit(_thought(None, TranslationStatus.FAILED))
    assert out[0].reason == "No English translation (Russian shown instead)."


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    monkeypatch.setattr(engine_mod, "build_engine_en", lambda v: ToneEngine(v.id))
    app = create_app(token=TOKEN, start_background=False)
    app.state.sessions.make_player = lambda _idx: ClockPlayer()
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_api_lists_english_voices_and_the_direction_picks_the_voice(client):
    ru = client.get("/api/speech/voices", headers=H).json()
    assert ru["auto"] == "silero-xenia" and all(v["language"] == "ru" for v in ru["voices"])  # unchanged
    en = client.get("/api/speech/voices?language=en", headers=H).json()
    assert en["auto"] == default_voice_en().id and all(v["language"] == "en" for v in en["voices"])

    client.patch("/api/settings", json={"speech": {"enabled": True, "english_voice": "kokoro-bm_george"}}, headers=H)
    assert client.get("/api/speech/status", headers=H).json()["voice"] == "silero-xenia"  # English → Russian
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)  # voice switches in background
    st = _status_when(client, "kokoro-bm_george")
    assert st["state"] == "ready" and st["voice"] == "kokoro-bm_george"  # Russian → English speaks English
    client.patch("/api/settings", json={"languages": {"direction": "en-ru"}}, headers=H)
    assert _status_when(client, "silero-xenia")["state"] == "ready"


def _status_when(client, voice: str) -> dict:
    import time  # noqa: PLC0415

    for _ in range(100):
        st = client.get("/api/speech/status", headers=H).json()
        if st["voice"] == voice and st["state"] == "ready":
            return st
        time.sleep(0.05)
    return st


def test_english_preview_reads_an_english_sample(client, monkeypatch):
    said = []
    sm = client.app.state.sessions
    orig = sm.preview

    async def spy(voice, text):
        said.append(text)
        return await orig(voice, text)

    monkeypatch.setattr(sm, "preview", spy)
    r = client.post("/api/speech/preview", json={"voice": "piper-en-lessac"}, headers=H)
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    assert said[0].startswith("Good morning!")
    client.post("/api/speech/preview", json={"voice": "silero-baya"}, headers=H)
    assert said[1].startswith("Здравствуйте")  # Russian voices keep the Russian sample


@pytest.mark.model
def test_real_english_voices_say_the_words():
    """Real Piper + Kokoro (needs the downloaded voices). Whisper checks are in the RE6 benchmark."""
    from churchtranslate.tts.voices_en import BY_ID_EN, build_engine_en  # noqa: PLC0415

    for vid in ("piper-en-lessac", "kokoro-af_heart"):
        eng = build_engine_en(BY_ID_EN[vid])
        eng.load()
        audio, sr = eng.synthesize(normalize_en("God comes to us only by grace, Romans 5:14."))
        assert 2.0 < len(audio) / sr < 8.0
        close = getattr(eng, "close", None)
        if close:
            close()


async def test_russian_to_english_translations_reach_the_voice_and_the_phones(client):
    """The engine passes Russian → English thoughts to the English voice and the phone page (RE6/RE7).
    TEST FIXTURE voice (ToneEngine)."""
    sm = client.app.state.sessions
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}, "speech": {"enabled": True}}, headers=H)
    _status_when(client, default_voice_en().id)
    got = []
    sm.speech.submit = _record(got)  # type: ignore[method-assign]
    client.patch("/api/settings", json={"recording": {"save_transcripts": False}}, headers=H)  # no stored session
    sm.listeners.session_started("ses_x", "t", "en")
    t = _thought("God is love.").model_copy(update={"session_id": "ses_x"})
    await sm._on_translation(t)  # noqa: SLF001
    assert got == [t] and sm.listeners.sentences[t.thought_id]["en"] == "God is love."


def _record(got):
    async def submit(t):
        got.append(t)

    return submit


def test_windows_gets_the_same_kokoro_voices_through_onnx(monkeypatch):
    """RE11: Windows has no Apple MLX; the owner's Kokoro voices (Michael, George, Heart) run through ONNX there."""
    import churchtranslate.tts.voices_en as ve  # noqa: PLC0415

    monkeypatch.setattr(ve.sys, "platform", "win32")
    eng = ve.build_engine_en(ve.BY_ID_EN["kokoro-am_michael"])
    assert isinstance(eng, ve.KokoroOnnxEngine) and (eng.speaker, eng.lang) == ("am_michael", "en-us")
    assert ve.build_engine_en(ve.BY_ID_EN["kokoro-bm_george"]).lang == "en-gb"  # type: ignore[attr-defined]
    assert all(sha for _u, _p, sha in eng.files())
    assert "windows" in ve.BY_ID_EN["kokoro-am_michael"].platforms


@pytest.mark.model
def test_real_kokoro_onnx_michael_says_the_words():
    """Real kokoro-onnx on this computer's processor (the Windows path, measured on the Mac)."""
    from churchtranslate.tts.voices_en import KokoroOnnxEngine  # noqa: PLC0415

    eng = KokoroOnnxEngine("kokoro-am_michael", "am_michael")
    eng.load()
    audio, sr = eng.synthesize(normalize_en("God comes to us only by grace, Romans 5:14."), 1.1)
    assert sr == 24000 and 2.0 < len(audio) / sr < 8.0


@pytest.fixture
def slow_client(monkeypatch):
    """Voices are ToneEngine TEST FIXTURES (no sound). With no output chosen the voice keeps real time silently."""
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    monkeypatch.setattr(engine_mod, "build_engine_en", lambda v: ToneEngine(v.id))
    app = create_app(token=TOKEN, start_background=False)
    app.state.sessions.make_player = lambda _idx: ClockPlayer(0.05)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_switching_direction_lets_the_old_voice_finish_its_own_sentences(slow_client):
    """Live 2026-11-18: after a direction switch the waiting English sentences went to the Russian voice ("not
    spoken") and waiting Russian ones were read by the English voice. Each voice now finishes its own sentences."""
    import time  # noqa: PLC0415

    client = slow_client
    sm = client.app.state.sessions
    said: list[tuple[str, str, str]] = []
    orig = sm.listeners.speech

    async def spy(seg, audio, sr):
        said.append((seg.thought_id, seg.voice_id, seg.status.value))
        await orig(seg, audio, sr)

    sm.listeners.speech = spy
    sm.store.upsert_speech = lambda _seg: None  # these test sentences belong to no saved session
    client.patch("/api/settings", json={"speech": {"enabled": True}}, headers=H)
    assert _status_when(client, "silero-xenia")["state"] == "ready"
    for i in range(3):  # three Russian sentences waiting for the Russian voice (English → Russian)
        t = ThoughtTranslation(session_id="s", sequence=i, source_segment_ids=["x"], start_s=i, end_s=i + 1,
                               en_text=f"Sentence {i}.", ru_text=f"Фраза {i}.",
                               status=TranslationStatus.TRANSLATED)  # fmt: skip
        t.thought_id = f"ru{i}"
        client.portal.call(sm.speech.submit, t)
    client.patch("/api/settings", json={"languages": {"direction": "ru-en"}}, headers=H)
    assert _status_when(client, default_voice_en().id)["state"] == "ready"
    en = _thought("Amen.")
    en.thought_id = "en0"
    client.portal.call(sm.speech.submit, en)
    for _ in range(500):
        if ("en0", default_voice_en().id, "spoken") in said:
            break
        time.sleep(0.02)
    finished = [(tid, v) for tid, v, st in said if st in ("spoken", "not_spoken")]
    assert finished == [("ru0", "silero-xenia"), ("ru1", "silero-xenia"), ("ru2", "silero-xenia"),
                        ("en0", default_voice_en().id)]  # fmt: skip
    assert all(st != "not_spoken" for _, _, st in said)
    assert sm.retiring is None
