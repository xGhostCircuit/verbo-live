"""Audio Studio > Audio output (owner 2026-12-19): outputs without inputs can be chosen and tested. Fake devices."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import churchtranslate.engine as engine_mod
from churchtranslate.api.app import create_app
from churchtranslate.audio import devices as dev
from churchtranslate.contracts import AudioOutputInfo
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer, check_tone

H = {"x-operator-token": "t"}


def out(i: int, api: str, name: str, **kw) -> AudioOutputInfo:
    return AudioOutputInfo(device_id=dev.stable_device_id(api, name), index=i, name=name, host_api=api, **kw)


SCARLETT = out(9, "Windows DirectSound", "Speakers (Focusrite USB Audio)", is_default=True)
TV = out(10, "Windows DirectSound", "SAMSUNG (NVIDIA High Definition Audio)")
WASAPI = out(13, "Windows WASAPI", "Speakers (Focusrite USB Audio)")
WINDOWS = [out(2, "MME", "Microsoft Sound Mapper - Output"), out(3, "MME", "Speakers (Focusrite USB Audio)"),
           out(8, "Windows DirectSound", "Primary Sound Driver"), SCARLETT, TV, WASAPI]  # fmt: skip


def test_windows_offers_each_output_once_and_keeps_a_saved_one():
    assert dev.outputs_to_offer(WINDOWS) == [SCARLETT, TV]
    assert dev.outputs_to_offer(WINDOWS, WASAPI.device_id) == [SCARLETT, TV, WASAPI]


def test_mac_offers_every_output():
    mac = [out(1, "Core Audio", "Scarlett 2i2 USB"), out(2, "Core Audio", "MacBook Pro Speakers")]
    assert dev.outputs_to_offer(mac) == mac


def test_outputs_without_inputs_are_found(monkeypatch):
    def d(name: str, api: int, outs: int) -> dict:
        return {"name": name, "hostapi": api, "max_output_channels": outs}

    # as Windows lists them: MME cuts the name at 31 letters, DirectSound's own default is an alias
    devs = [d("SAMSUNG (NVIDIA High Definition", 0, 2), d("Analogue 1 + 2 (Focusrite USB Audio)", 1, 0),
            d("Primary Sound Driver", 1, 2), d("SAMSUNG (NVIDIA High Definition Audio)", 1, 2),
            d("Speakers (Realtek Audio)", 1, 2)]  # fmt: skip
    monkeypatch.setattr(dev.sd, "query_devices", lambda: devs)
    monkeypatch.setattr(
        dev.sd,
        "query_hostapis",
        lambda: [
            {"name": "MME", "default_output_device": 0},
            {"name": "Windows DirectSound", "default_output_device": 2},
        ],
    )
    monkeypatch.setattr(dev, "os_device_metadata", lambda _names: {})
    got = dev.outputs_to_offer(dev.enumerate_outputs())
    assert [(o.index, o.is_default, o.this_computer) for o in got] == [(3, True, False), (4, False, True)]


def test_the_test_sound_is_soft():
    tone = check_tone()
    assert 1.4 < len(tone) / 48000 < 1.6 and 0.1 < abs(tone).max() < 0.13


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    app = create_app(token="t", start_background=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.made = []
        app.state.sessions.make_player = lambda i: c.made.append(i) or ClockPlayer(0.01)
        app.state.sessions.route_outputs = lambda i: dev.OutputRoute(i, "x")
        app.state.sessions.engine.registry._outputs = {o.device_id: o for o in WINDOWS}  # noqa: SLF001
        yield c


def test_choose_an_output_and_play_the_test_sound(client):
    r = client.get("/api/audio/outputs", headers=H).json()
    assert [o["name"] for o in r["outputs"]] == [SCARLETT.name, TV.name] and r["chosen"] is None
    assert client.post("/api/audio/outputs/test", json={"device_id": SCARLETT.device_id}, headers=H).status_code == 200
    assert client.post("/api/audio/outputs/test", json={}, headers=H).status_code == 200
    assert client.made == [9, None]
    assert client.post("/api/audio/outputs/test", json={"device_id": "dev_gone"}, headers=H).status_code == 404
    assert client.post("/api/audio/outputs/test", json={}).status_code == 401


def test_the_voice_uses_the_chosen_output_and_follows_renumbering(client):
    sessions = client.app.state.sessions
    body = {"speech": {"enabled": True, "output_device_id": SCARLETT.device_id}}
    assert client.patch("/api/settings", json=body, headers=H).status_code == 200
    assert sessions.output_route.system_index == 9 and sessions.speech is not None
    registry = sessions.engine.registry
    registry._outputs = {SCARLETT.device_id: SCARLETT.model_copy(update={"index": 4})}  # noqa: SLF001
    client.patch("/api/settings", json={"speech": {"volume": 0.5}}, headers=H)
    assert sessions.output_route.system_index == 4
    registry._outputs = {}  # noqa: SLF001
    client.patch("/api/settings", json={"speech": {"volume": 0.6}}, headers=H)
    assert client.get("/api/speech/status", headers=H).json()["state"] == "error"
