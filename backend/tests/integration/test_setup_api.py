"""Setup wizard report (step 14): built from the real state; finishing it is a normal settings change."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


@pytest.fixture
def client():
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_report_lists_every_step_and_follows_settings(client):
    d = client.get("/api/setup", headers=H).json()
    ids = [s["id"] for s in d["steps"]]
    assert ids == ["audio", "models", "translation", "voice", "phones", "internet"]
    by = {s["id"]: s for s in d["steps"]}
    assert by["voice"]["required"] is False and by["internet"]["state"] == "optional"
    assert by["translation"]["state"] == "ok" and d["completed"] is False
    client.patch("/api/settings", json={"translation": {"enabled": False}}, headers=H)
    by = {s["id"]: s for s in client.get("/api/setup", headers=H).json()["steps"]}
    assert by["translation"]["state"] == "todo"
    client.patch("/api/settings", json={"general": {"setup_completed": True}}, headers=H)
    assert client.get("/api/setup", headers=H).json()["completed"] is True
    assert client.get("/api/setup").status_code == 401


def test_settings_export_import_restore_over_the_api(client):
    r = client.get("/api/settings/export", headers=H)
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    doc = r.json()
    doc["settings"]["general"]["default_session_name"] = "Imported"
    r = client.post("/api/settings/import", json=doc, headers=H)
    assert r.status_code == 200 and r.json()["settings"]["general"]["default_session_name"] == "Imported"
    before = r.json()["backup_of_previous"]
    assert before in [b["name"] for b in client.get("/api/settings/backups", headers=H).json()["backups"]]
    bad = client.post("/api/settings/import", json={"settings": {"asr": {"step_s": 99}}}, headers=H)
    assert bad.status_code == 422
    r = client.post("/api/settings/restore", json={"name": before}, headers=H)
    assert r.status_code == 200 and r.json()["settings"]["general"]["default_session_name"] != "Imported"
    assert client.post("/api/settings/restore", json={"name": "nope.json"}, headers=H).status_code == 404
    assert client.post("/api/settings/import", json=doc).status_code == 401


def test_profile_override_changes_the_auto_models(client):
    auto = client.get("/api/models", headers=H).json()["recommendation"]
    client.patch("/api/settings", json={"performance": {"profile": "lightweight"}}, headers=H)
    light = client.get("/api/models", headers=H).json()["recommendation"]
    assert light["memory_budget_gb"] <= 11.2 and light["memory_budget_gb"] <= auto["memory_budget_gb"]
    assert "Lightweight" in light["budget_basis"]


def test_language_registry_lists_only_working_languages_with_install_status(client):
    d = client.get("/api/languages", headers=H).json()
    by = {x["code"]: x for x in d["languages"]}
    assert set(by) == {"en", "ru"}
    assert by["en"]["role"] == "source" and by["ru"]["native"] == "Русский"
    assert by["ru"]["bible"] == "Синодальный перевод" and by["ru"]["bible_installed"] is True
    assert by["ru"]["listeners_get"] == "text"  # voice is off by default
    assert isinstance(by["ru"]["translation"], list)


def test_manual_review_pack_export_preview_and_apply(client):
    from churchtranslate.contracts import ThoughtTranslation, TranslationStatus  # noqa: PLC0415

    store = client.app.state.sessions.store
    store.create_session("ses_r", "Review me", "file:x", "t", "t")
    t = ThoughtTranslation(session_id="ses_r", sequence=4, source_segment_ids=["a"], start_s=0, end_s=1,
                           en_text="Grace and peace.", ru_text="Благодать и мир.",
                           status=TranslationStatus.TRANSLATED)  # fmt: skip
    store.upsert_translation(t)
    pack = client.get("/api/sessions/ses_r/review-pack.txt", headers=H)
    assert pack.status_code == 200 and "n=4\nEN: Grace and peace.\nRU: Благодать и мир." in pack.text
    reply = '{"n": 4, "ru": "Благодать вам и мир.", "why": "closer to the Synodal greeting"}'
    pre = client.post("/api/sessions/ses_r/review-import", json={"reply": reply}, headers=H).json()
    assert pre["usable"] == 1 and pre["applied"] == 0
    assert store.translation("ses_r", t.thought_id).effective_ru == "Благодать и мир."  # preview changes nothing
    done = client.post("/api/sessions/ses_r/review-import", json={"reply": reply, "apply": True}, headers=H).json()
    assert done["applied"] == 1
    saved = store.translation("ses_r", t.thought_id)
    assert saved.effective_ru == "Благодать вам и мир." and saved.ru_text == "Благодать и мир."
    assert saved.revisions[-1].author == "reviewer-import"
    assert client.get("/api/sessions/nope/review-pack.txt", headers=H).status_code == 404
