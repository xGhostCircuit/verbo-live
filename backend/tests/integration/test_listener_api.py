"""Operator side of phone listening (step 10): turning it on opens a separate port; QR only for our own address."""

from __future__ import annotations

import socket
import types

import httpx
import pytest
from fastapi.testclient import TestClient

import churchtranslate.api.app as app_mod
import churchtranslate.engine as engine_mod
from churchtranslate.api.app import create_app
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(engine_mod, "build_engine", lambda v: ToneEngine(v.id))
    monkeypatch.setattr(app_mod, "listener_urls", lambda port: [
        {"url": f"http://192.168.1.20:{port}/", "kind": "ip", "interface": "en0", "primary": True}])  # fmt: skip
    app = create_app(token=TOKEN, start_background=False)
    app.state.listener.default_host = "127.0.0.1"  # tests never open a port to the network
    app.state.sessions.make_player = lambda _idx: ClockPlayer()
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def test_listener_off_by_default_then_serves_phones_on_its_own_port(client):
    st = client.get("/api/listener/status", headers=H).json()
    assert st["enabled"] is False and st["state"] == "off" and st["urls"] == []
    assert client.get("/api/listener/qr.svg", headers=H).status_code == 404
    port = free_port()
    r = client.patch("/api/settings", json={"listener": {"enabled": True, "port": port}}, headers=H)
    assert r.status_code == 200
    st = client.get("/api/listener/status", headers=H).json()
    assert st["state"] == "running" and st["urls"][0]["url"] == f"http://192.168.1.20:{port}/"
    qr = client.get("/api/listener/qr.svg", headers=H)
    assert qr.status_code == 200 and qr.headers["content-type"] == "image/svg+xml" and b"<svg" in qr.content
    assert client.get("/api/listener/qr.svg?i=5", headers=H).status_code == 404
    assert client.get("/api/listener/qr.svg").status_code == 401
    phone = httpx.get(f"http://127.0.0.1:{port}/", timeout=5)
    assert phone.status_code == 200 and "Начать слушать" in phone.text
    assert httpx.get(f"http://127.0.0.1:{port}/api/settings", headers=H, timeout=5).status_code == 404
    client.patch("/api/settings", json={"listener": {"enabled": False}}, headers=H)
    assert client.get("/api/listener/status", headers=H).json()["state"] == "off"
    # Closed: refused at once on macOS/Linux; Windows retries a refused local port for ~2 s, so that is a timeout
    with pytest.raises((httpx.ConnectError, httpx.ConnectTimeout)):
        httpx.get(f"http://127.0.0.1:{port}/", timeout=2)


def test_port_in_use_is_reported_not_fatal(client):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        client.patch("/api/settings", json={"listener": {"enabled": True, "port": port}}, headers=H)
        st = client.get("/api/listener/status", headers=H).json()
        assert st["state"] == "error" and "already in use" in st["error"]


def test_the_computer_stays_silent_unless_the_operator_asks(client):
    """Owner 2026-11-18: "when I click Start session only the phones or the chosen output play; the computer stays
    silent; a button if I want to hear it through the computer speakers"."""
    from churchtranslate.audio.devices import OutputRoute  # noqa: PLC0415

    sessions = client.app.state.sessions
    sessions.route_outputs = lambda _idx: OutputRoute(computer_index=1, computer_name="MacBook Pro Speakers")
    made = []
    sessions.make_player = lambda idx: made.append(idx) or ClockPlayer()
    client.patch("/api/settings", json={"speech": {"enabled": True, "voice": "piper-ruslan"}}, headers=H)
    st = client.get("/api/speech/status", headers=H).json()
    assert st["state"] == "ready" and st["listen_here"] is False and st["output_name"] is None
    player = sessions.speech.player
    assert player.targets() == [] and made == []  # nothing opened: phones only
    assert client.post("/api/speech/listen", json={}, headers=H).json()["listen_here"] is True
    assert player.targets() == [1]  # the operator hears it on the computer
    client.post("/api/speech/unlisten", json={}, headers=H)
    assert player.targets() == []


def test_starting_the_listener_keeps_token_redaction_in_logs(client):
    import logging  # noqa: PLC0415

    from churchtranslate.logsafe import RedactingFilter  # noqa: PLC0415

    client.patch("/api/settings", json={"listener": {"enabled": True, "port": free_port()}}, headers=H)
    assert client.get("/api/listener/status", headers=H).json()["state"] == "running"
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        assert any(isinstance(f, RedactingFilter) for f in logging.getLogger(name).filters), name


def test_tunnel_token_is_write_only(client, monkeypatch, tmp_path):
    import churchtranslate.listener.tunnel as tun_mod  # noqa: PLC0415

    monkeypatch.setattr(tun_mod, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: None)
    secret = "eyJhIjoiMTIzIiwidCI6ImFiYyJ9-not-a-real-token"
    assert client.put("/api/remote/token", json={"token": "short"}, headers=H).status_code == 422
    assert client.put("/api/remote/token", json={"token": secret}).status_code == 401
    r = client.put("/api/remote/token", json={"token": secret}, headers=H)
    assert r.status_code == 200 and secret not in r.text and r.json()["remote"]["has_token"] is True
    for path in ["/api/listener/status", "/api/settings"]:
        assert secret not in client.get(path, headers=H).text
    assert client.delete("/api/remote/token", headers=H).json()["remote"]["has_token"] is False


def test_internet_only_listens_on_this_computer_only(client, monkeypatch):
    import churchtranslate.listener.tunnel as tun_mod  # noqa: PLC0415

    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: None)
    srv = client.app.state.listener
    srv.default_host = "0.0.0.0"  # the real default; nothing binds it in this test because LAN listening is off
    port = free_port()
    client.patch("/api/settings", json={"listener": {"enabled": False, "port": port},
                                        "remote": {"enabled": True, "mode": "quick"}}, headers=H)  # fmt: skip
    st = client.get("/api/listener/status", headers=H).json()
    assert srv.state == "running" and srv.host == "127.0.0.1"
    assert st["urls"] == [] and st["remote"]["state"] == "not_installed"
    assert client.get("/api/listener/qr.svg?remote=1", headers=H).status_code == 404  # no address yet
    client.patch("/api/settings", json={"remote": {"enabled": False}}, headers=H)


def test_windows_listener_takes_its_port_for_exclusive_use(monkeypatch):
    """Windows: SO_REUSEADDR would let a second program share the phone port, so the listener asks for exclusive use."""
    import churchtranslate.listener.app as lapp  # noqa: PLC0415

    seen: list[int] = []

    class Sock:
        def setsockopt(self, _level, opt, _val):
            seen.append(opt)

        def bind(self, _addr):
            raise OSError(10013, "An attempt was made to access a socket in a way forbidden by its access permissions")

        def close(self):
            pass

    monkeypatch.setattr(lapp, "sys", types.SimpleNamespace(platform="win32"))  # this module only
    fake_socket = types.SimpleNamespace(socket=lambda *_a: Sock(), AF_INET=socket.AF_INET,
                                        SOCK_STREAM=socket.SOCK_STREAM, SOL_SOCKET=socket.SOL_SOCKET,
                                        SO_REUSEADDR=socket.SO_REUSEADDR, SO_EXCLUSIVEADDRUSE=-5)  # fmt: skip
    monkeypatch.setattr(lapp, "socket", fake_socket)  # this module only
    from churchtranslate.listener.hub import ListenerHub  # noqa: PLC0415

    srv = lapp.ListenerServer(ListenerHub(), host="127.0.0.1")
    import asyncio  # noqa: PLC0415

    asyncio.run(srv.start(8780))
    assert seen == [-5]
    assert srv.state == "error" and "already in use" in (srv.error or "")
