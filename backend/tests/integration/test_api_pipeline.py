from __future__ import annotations

import asyncio
import importlib.util
import platform
import re
import sys
import time

import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app
from tests.conftest import FIXTURES, FakeTranslator, ScriptedAsr

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}
FIXTURE = FIXTURES / "synthetic_sermon_16k.wav"
REFERENCE = (FIXTURES / "synthetic_sermon_16k.txt").read_text().strip()


@pytest.fixture
def client():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_operator_api_requires_token(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/settings").status_code == 401
    assert client.get("/api/settings", headers={"x-operator-token": "wrong"}).status_code == 401
    assert client.get("/api/settings", headers=H).status_code == 200


def test_operator_api_rejects_non_local_host_header():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://church.example.org") as c:
        r = c.get("/api/settings", headers=H)
    assert r.status_code == 403  # blocks DNS-rebinding / accidental LAN or tunnel exposure


def test_websocket_requires_token(client):
    from starlette.websockets import WebSocketDisconnect  # noqa: PLC0415

    with pytest.raises(WebSocketDisconnect), client.websocket_connect("ws://127.0.0.1/ws/operator?token=bad") as ws:
        ws.receive_json()
    with client.websocket_connect(f"ws://127.0.0.1/ws/operator?token={TOKEN}") as ws:
        assert ws.receive_json()["type"] == "hello"


def test_settings_patch_validates_and_reset_works(client):
    r = client.patch("/api/settings", json={"asr": {"step_s": 0.01}}, headers=H)
    assert r.status_code == 422
    r = client.patch("/api/settings", json={"asr": {"step_s": 2.0}}, headers=H)
    assert r.json()["settings"]["asr"]["step_s"] == 2.0
    r = client.post("/api/settings/reset?section=asr", headers=H)
    assert r.json()["settings"]["asr"]["step_s"] == 1.0
    assert client.post("/api/settings/reset?section=nope", headers=H).status_code == 404


def test_device_listing_uses_real_portaudio(client):
    r = client.get("/api/audio/devices", headers=H)
    assert r.status_code == 200
    for d in r.json()["devices"]:
        assert d["max_input_channels"] > 0 and d["device_id"].startswith("dev_")


def test_device_session_without_configured_input_is_refused_clearly(client):
    r = client.post("/api/session/start", json={"source": "device"}, headers=H)
    assert r.status_code == 409 and "Audio Studio" in r.json()["detail"]


def _wait_for_session_end(client, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if client.get("/api/session", headers=H).json()["session"] is None:
            return
        time.sleep(0.05)
    raise TimeoutError


def test_file_replay_end_to_end_with_scripted_asr(client):
    """Full path: file source -> routing -> resample -> stabilizer -> segments -> SQLite -> export.
    ASR is a TEST FIXTURE here (scripted words); real inference is covered below."""
    sessions = client.app.state.sessions
    words = REFERENCE.split()
    script = [(w, 0.3 + i * 0.32, 0.3 + i * 0.32 + 0.28) for i, w in enumerate(words)]

    async def fake_provider(_p, _m):
        return ScriptedAsr(script, lambda: sessions.transcriber._buf_offset_s)  # noqa: SLF001

    async def fake_translator(_m):
        return FakeTranslator()

    sessions.get_provider = fake_provider
    sessions.get_translator = fake_translator
    r = client.post("/api/session/start", json={"name": "Replay", "source": "file", "file_path": str(FIXTURE),
                                                 "realtime": False}, headers=H)  # fmt: skip
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    _wait_for_session_end(client)
    segs = client.get(f"/api/sessions/{sid}/segments", headers=H).json()["segments"]
    assert " ".join(s["verbatim_text"] for s in segs) == REFERENCE
    hist = client.get("/api/sessions", headers=H).json()["sessions"]
    assert hist[0]["session_id"] == sid and hist[0]["status"] == "ended"
    txt = client.get(f"/api/sessions/{sid}/export.txt", headers=H).text
    assert txt.strip() == REFERENCE
    # translation coverage: every English segment is in exactly one translated thought, in order
    trs = client.get(f"/api/sessions/{sid}/translations", headers=H).json()["translations"]
    assert [sid_ for t in trs for sid_ in t["source_segment_ids"]] == [s["segment_id"] for s in segs]
    assert all(t["status"] == "translated" and t["ru_text"].startswith("RU[") for t in trs)
    assert [t["sequence"] for t in trs] == list(range(len(trs)))


def _wer(ref: str, hyp: str) -> float:
    norm = lambda s: re.sub(r"[^\w\s']", " ", s.lower()).split()  # noqa: E731
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


MLX = sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_whisper")


@pytest.mark.model
@pytest.mark.skipif(not MLX, reason="MLX Whisper needs Apple Silicon")
def test_real_mlx_whisper_streaming_on_synthetic_fixture():
    """Real local inference (downloads whisper-small ~480 MB on first run).
    Synthetic TTS audio: this proves the streaming pipeline works with a real
    model, NOT that accuracy is adequate for real sermons."""
    from churchtranslate.cli import _transcribe  # noqa: PLC0415

    result = asyncio.run(_transcribe(FIXTURE, "mlx_whisper", "mlx-community/whisper-small-mlx"))
    hyp = " ".join(s["text"] for s in result["segments"])
    ref = REFERENCE.replace("three", "3").replace("sixteen", "16")  # Whisper writes numerals
    assert _wer(ref, hyp) < 0.05, hyp
    assert result["streaming_rtf"] < 1.0  # keeps up with real time on this machine
    seqs = [s["seq"] for s in result["segments"]]
    assert seqs == sorted(set(seqs))


@pytest.mark.model
@pytest.mark.skipif(not MLX, reason="MLX Whisper needs Apple Silicon")
def test_cached_model_loads_with_all_network_blocked(monkeypatch):
    """Church computers must work offline once models are installed (F3/F4)."""
    import socket  # noqa: PLC0415

    from churchtranslate.asr.providers import MlxWhisperProvider  # noqa: PLC0415

    real_connect = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"network blocked in test: {addr}")
        return real_connect(self, addr)

    MlxWhisperProvider("mlx-community/whisper-small-mlx").load()  # ensure cached (may download)
    monkeypatch.setattr(socket.socket, "connect", guard)
    p = MlxWhisperProvider("mlx-community/whisper-small-mlx")
    p.load()
    assert not p.downloaded_now


def test_operator_correction_keeps_original_and_updates_exports(client):
    sessions = client.app.state.sessions
    store = sessions.store
    from churchtranslate.contracts import FinalTranscriptSegment  # noqa: PLC0415

    store.create_session("ses_x", "Test", "file:x", "t", "t")
    text = "Melkizedek blessed Abram."
    seg = FinalTranscriptSegment(
        session_id="ses_x", sequence=0, start_s=0, end_s=1, verbatim_text=text,
        readable_text=text, words=[], asr_provider="t", asr_model="t",
    )  # fmt: skip
    store.add_segment(seg)
    url = f"/api/sessions/ses_x/segments/{seg.segment_id}/revisions"
    r = client.post(url, json={"text": "Melchizedek blessed Abram.", "reason": "name spelling"}, headers=H)
    assert r.status_code == 200, r.text
    got = client.get("/api/sessions/ses_x/segments", headers=H).json()["segments"][0]
    assert got["verbatim_text"] == "Melkizedek blessed Abram."  # original recognized text preserved
    assert got["effective_text"] == "Melchizedek blessed Abram."
    assert got["revisions"][0]["old"] == "Melkizedek blessed Abram." and got["revisions"][0]["author"] == "operator"
    assert client.get("/api/sessions/ses_x/export.txt", headers=H).text.strip() == "Melchizedek blessed Abram."
    assert client.post(url, json={"text": "Melchizedek blessed Abram."}, headers=H).status_code == 422
    assert client.post("/api/sessions/ses_x/segments/nope/revisions", json={"text": "x"}, headers=H).status_code == 404


def test_internet_check_targets_are_validated(client):
    r = client.patch("/api/settings", json={"network": {"internet_check_targets": ["not-a-target"]}}, headers=H)
    assert r.status_code == 422
    r = client.patch("/api/settings", json={"network": {"internet_check_targets": ["1.1.1.1:443"]}}, headers=H)
    assert r.status_code == 200


def test_blind_review_saves_answers_and_reveals_models_only_in_summary(client, tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    from churchtranslate.api import review  # noqa: PLC0415

    d = tmp_path / "eval" / "translation_review_test"
    d.mkdir(parents=True)
    rows = lambda ru: [{"passage": "p", "en": "God is good.", "ru": ru}]  # noqa: E731
    (d / "results.json").write_text(json.dumps([{"model": "org/ModelA", "rows": rows("Бог благ.")},
                                                {"model": "org/ModelB", "rows": rows("Бог хороший.")}]))  # fmt: skip
    monkeypatch.setattr(review, "EVAL_DIR", tmp_path / "eval")
    s = client.get("/api/review/translation_review_test", headers=H).json()
    assert "ModelA" not in json.dumps(s["sentences"])  # blind
    opt = {o["ru"]: o["key"] for o in s["sentences"][0]["options"]}
    body = {"reviewer": "Owner", "sentences": {"0": {"best": opt["Бог благ."], "reference": "Бог благ.",
            "options": {opt["Бог хороший."]: {"issues": ["unnatural"]}}}}}  # fmt: skip
    assert client.put("/api/review/translation_review_test/answers", json=body, headers=H).status_code == 200
    summ = client.get("/api/review/translation_review_test/summary", headers=H).json()
    by = {m["model"]: m for m in summ["models"]}
    assert by["ModelA"]["best"] == 1 and by["ModelB"]["issues"]["unnatural"] == 1 and summ["reviewed"] == 1
    assert client.get("/api/review/..%2F..%2Fetc", headers=H).status_code == 404  # path traversal refused
    assert client.get("/api/review/translation_review_missing", headers=H).status_code == 404
    assert client.get("/api/does-not-exist", headers=H).status_code == 404


def test_operator_can_correct_or_accept_flagged_translations(client):
    from churchtranslate.contracts import ThoughtTranslation, TranslationStatus  # noqa: PLC0415

    store = client.app.state.sessions.store
    store.create_session("ses_t", "T", "file:x", "t", "t")
    t = ThoughtTranslation(session_id="ses_t", sequence=0, source_segment_ids=["a"], start_s=0, end_s=1,
                           en_text="God sets the solitary in families.", ru_text="Бог селят одиноких в семьи.",
                           status=TranslationStatus.TRANSLATED, needs_attention=True)  # fmt: skip
    store.upsert_translation(t)
    base = f"/api/sessions/ses_t/translations/{t.thought_id}"
    r = client.post(f"{base}/revisions", json={"text": "Бог одиноких вводит в дом.", "reason": "grammar"}, headers=H)
    assert r.status_code == 200, r.text
    got = r.json()["translation"]
    assert got["ru_text"] == "Бог селят одиноких в семьи."  # model output kept in history
    assert got["effective_ru"] == "Бог одиноких вводит в дом." and not got["needs_attention"]
    assert "Бог одиноких вводит в дом." in client.get("/api/sessions/ses_t/export.txt?lang=ru", headers=H).text
    t2 = ThoughtTranslation(
        session_id="ses_t",
        sequence=1,
        source_segment_ids=["b"],
        start_s=1,
        end_s=2,
        en_text="x",
        ru_text="y",
        status=TranslationStatus.TRANSLATED,
        needs_attention=True,
    )
    store.upsert_translation(t2)
    r = client.post(f"/api/sessions/ses_t/translations/{t2.thought_id}/acknowledge", json={"note": "ok"}, headers=H)
    assert not r.json()["translation"]["needs_attention"]
    assert r.json()["translation"]["verification"]["operator_accepted"]
    assert client.post("/api/sessions/ses_t/translations/nope/acknowledge", json={}, headers=H).status_code == 404


def test_screen_page_is_always_revalidated_so_updates_show(client):
    """2026-11-18: after an update the app window kept the old screens (the new English highlight did not show)."""
    from churchtranslate.api.app import WEB_DIST  # noqa: PLC0415

    if not (WEB_DIST / "index.html").is_file():
        pytest.skip("screens not built")
    r = client.get("/")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert client.get("/live").headers["cache-control"] == "no-cache"  # any screen address
