"""Boost audio (Audio Studio, owner 2026-12-06): one device's boost is saved without touching another's."""

from __future__ import annotations

from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app

H = {"x-operator-token": "test-token"}


def test_boost_is_saved_per_device_and_can_be_turned_off():
    app = create_app(token="test-token", start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        patch = lambda dev, db: c.patch(  # noqa: E731
            "/api/settings", json={"audio_processing": {"device_boost_db": {dev: db}}}, headers=H
        )
        assert patch("mixer", 50).status_code == 200
        r = patch("scarlett", 10).json()["settings"]["audio_processing"]["device_boost_db"]
        assert r["mixer"] == 50 and r["scarlett"] == 10  # the other device is untouched
        assert patch("mixer", 0).json()["settings"]["audio_processing"]["device_boost_db"]["mixer"] == 0  # Off
        assert patch("mixer", 70).status_code == 422  # never more than +60 dB
