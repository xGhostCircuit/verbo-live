"""Model manager API (step 14): list with status + readiness, refusals. Nothing is downloaded here."""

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


def test_model_list_has_status_license_and_offline_readiness(client):
    r = client.get("/api/models/manager", headers=H)
    assert r.status_code == 200
    d = r.json()
    kinds = {i["kind"] for i in d["items"]}
    assert kinds == {"translation", "asr", "voice"}
    for i in d["items"]:
        assert i["license"] and i["state"] in ("installed", "partial", "missing", "built_in")
    roles = {p["role"] for p in d["readiness"]["parts"]}
    assert {"speech recognition", "translation"} <= roles  # voice is off by default
    assert isinstance(d["readiness"]["ready_offline"], bool) and d["free_bytes"] > 0
    assert client.get("/api/models/manager").status_code == 401


def test_cannot_remove_what_is_in_use_or_unknown(client):
    d = client.get("/api/models/manager", headers=H).json()
    used = next(i for i in d["items"] if i["in_use"])
    r = client.post("/api/models/remove", json={"id": used["id"]}, headers=H)
    assert r.status_code == 409 and "in use" in r.json()["detail"]
    assert client.post("/api/models/remove", json={"id": "asr:nope"}, headers=H).status_code == 404
    assert client.post("/api/models/download", json={"id": "voice:macos-say"}, headers=H).status_code in (404, 409)
