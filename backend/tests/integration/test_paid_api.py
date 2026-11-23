"""Paid AI operator API (owner 2026-11-19). Keys are write-only; nothing paid runs without key + limit."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}
KEY = "sk-proj-" + "a" * 60 + "WXYZ"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CT_SECRETS_BACKEND", "file")
    app = create_app(token=TOKEN, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_key_is_write_only_and_needs_the_operator_token(client):
    assert client.get("/api/paid").status_code == 401
    assert client.put("/api/paid/key", json={"provider": "openai", "key": KEY}).status_code == 401
    r = client.put("/api/paid/key", json={"provider": "openai", "key": KEY}, headers=H)
    assert r.status_code == 200 and KEY not in r.text
    info = client.get("/api/paid", headers=H).json()
    assert info["keys"]["openai"] == {"saved": True, "ends_with": "WXYZ"}
    assert info["keys"]["anthropic"]["saved"] is False
    assert KEY not in client.get("/api/settings", headers=H).text  # never in settings or their export
    assert KEY not in client.get("/api/settings/export", headers=H).text
    assert client.put("/api/paid/key", json={"provider": "openai", "key": "bad key!"}, headers=H).status_code == 422
    r = client.delete("/api/paid/key/openai", headers=H).json()
    assert r["keys"]["openai"]["saved"] is False


def test_paid_is_off_until_chosen_and_the_limit_is_raised(client):
    st = client.get("/api/paid", headers=H).json()["status"]
    assert st["chosen"] == "local" and st["speaking"] == "local" and st["limit_usd"] == 0.0
    r = client.patch("/api/settings", json={"paid_ai": {"engine": "openai_voice", "monthly_limit_usd": 10}},
                     headers=H)  # fmt: skip
    assert r.status_code == 200
    assert client.get("/api/paid", headers=H).json()["status"]["chosen"] == "openai_voice"
    bad = client.patch("/api/settings", json={"paid_ai": {"monthly_limit_usd": -1}}, headers=H)
    assert bad.status_code == 422
    assert client.post("/api/session/engine", json={"engine": "local"}, headers=H).status_code == 409  # no session
