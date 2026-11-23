"""Cloudflare tunnel supervisor (step 11). Uses a FAKE cloudflared script (test fixture), never the real service."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churchtranslate.listener import tunnel as tun_mod
from churchtranslate.listener.app import create_listener_app
from churchtranslate.listener.hub import ListenerHub
from churchtranslate.listener.tunnel import Tunnel


def stores_permissions(folder: Path) -> bool:
    """False on filesystems without Unix permissions (exFAT/FAT): chmod 600 reads back as something else."""
    probe = folder / ".perm-probe"
    probe.write_text("x")
    try:
        probe.chmod(0o600)
        return oct(probe.stat().st_mode)[-3:] == "600"
    finally:
        probe.unlink()


def fake_cloudflared(tmp_path: Path, body: str) -> str:
    """A stand-in executable that prints cloudflared-like log lines to stderr."""
    script = tmp_path / "fake_cloudflared.py"
    script.write_text(f"import sys, os, time\n{body}\n")
    if sys.platform == "win32":
        p = tmp_path / "cloudflared.cmd"
        p.write_text(f'@"{sys.executable}" "{script}" %*\r\n')
        return str(p)
    p = tmp_path / "cloudflared"  # sh wrapper: the interpreter path may contain spaces (not allowed after #!)
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    p.chmod(0o755)
    return str(p)


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    monkeypatch.setattr(tun_mod, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(tun_mod, "PROBE_EVERY_S", 0.05)


async def wait_for(cond, timeout=10.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError("timed out")
        await asyncio.sleep(0.05)


async def test_not_installed_is_reported(monkeypatch):
    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: None)
    t = Tunnel()
    await t.apply(True, "quick", "", 8780)
    assert t.state == "not_installed" and "brew install cloudflared" in (t.error or "")


async def test_named_needs_token_and_hostname(monkeypatch, tmp_path):
    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: fake_cloudflared(tmp_path, "time.sleep(30)"))
    t = Tunnel()
    await t.apply(True, "named", "listen.example.org", 8780)
    assert t.state == "error" and "token" in (t.error or "")
    await t.stop()


async def test_quick_tunnel_url_is_read_and_a_change_is_flagged(monkeypatch, tmp_path):
    body = (
        "n = int(open(os.environ['COUNT']).read()) if os.path.exists(os.environ['COUNT']) else 0\n"
        "open(os.environ['COUNT'], 'w').write(str(n + 1))\n"
        "print(f'INF |  https://first-{n}-abc.trycloudflare.com  |', file=sys.stderr, flush=True)\n"
        "print('INF Registered tunnel connection connIndex=0', file=sys.stderr, flush=True)\n"
        "time.sleep(0.3)\n"  # exits: the supervisor must restart it
    )
    monkeypatch.setenv("COUNT", str(tmp_path / "count"))
    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: fake_cloudflared(tmp_path, body))
    t = Tunnel()
    await t.apply(True, "quick", "", 8780)
    await wait_for(lambda: t.url == "https://first-0-abc.trycloudflare.com/")
    await wait_for(lambda: t.previous_url is not None, timeout=15)  # restarted after ~2 s with a new address
    assert (
        t.previous_url == "https://first-0-abc.trycloudflare.com/" and t.url == "https://first-1-abc.trycloudflare.com/"
    )
    assert t.restarts >= 1
    await t.stop()
    assert t.state == "off"


async def test_named_token_goes_by_environment_not_command_line(monkeypatch, tmp_path):
    out = tmp_path / "seen.txt"
    body = f"open({str(out)!r}, 'w').write(repr(sys.argv) + '|' + os.environ.get('TUNNEL_TOKEN', ''))\ntime.sleep(30)"
    monkeypatch.setattr(tun_mod, "find_cloudflared", lambda: fake_cloudflared(tmp_path, body))
    tun_mod.save_token("eyJTESTTOKEN-0123456789abcdef")
    if sys.platform != "win32" and stores_permissions(tun_mod.token_path().parent):
        # Windows: the per-user AppData folder's permissions protect it. exFAT/FAT drives (the dev project drive,
        # where test temp files may live) cannot store Unix permissions at all; the real app data folder is APFS.
        assert oct(tun_mod.token_path().stat().st_mode)[-3:] == "600"
    t = Tunnel()
    await t.apply(True, "named", "listen.example.org", 8780)
    await wait_for(out.exists)
    argv, env = out.read_text().split("|")
    assert "eyJTESTTOKEN" not in argv and env == "eyJTESTTOKEN-0123456789abcdef"
    assert t.url == "https://listen.example.org/"
    assert "eyJTESTTOKEN" not in repr(t.status())  # status (sent to the UI) never contains the token
    await t.stop()


def test_church_address_learned_only_from_our_own_probe_through_the_tunnel():
    h = ListenerHub()
    h.local_url = lambda: "http://192.168.1.20:8780/"
    with TestClient(create_listener_app(h), base_url="http://127.0.0.1:8780", client=("127.0.0.1", 50000)) as c:
        cf = {"cf-ray": "1", "cf-connecting-ip": "203.0.113.7"}
        c.get("/healthz", params={"probe": "wrong"}, headers=cf)
        assert h.church_public_ip is None  # a phone cannot set it
        c.get("/healthz", params={"probe": h.probe_secret}, headers=cf)
        assert h.church_public_ip == "203.0.113.7"

    # The same check from a LAN phone (not via cloudflared) is ignored even with the right marker.
    h2 = ListenerHub()
    with TestClient(create_listener_app(h2), client=("192.168.1.30", 5000)) as c:
        c.get("/healthz", params={"probe": h2.probe_secret}, headers={"cf-connecting-ip": "203.0.113.7"})
    assert h2.church_public_ip is None


def test_phone_on_the_church_network_is_offered_the_direct_wifi_page():
    h = ListenerHub()
    h.local_url = lambda: "http://192.168.1.20:8780/"
    h.church_public_ip = "203.0.113.7"
    with TestClient(create_listener_app(h), client=("127.0.0.1", 50000)) as c:
        with c.websocket_connect("/ws", headers={"cf-ray": "1", "cf-connecting-ip": "203.0.113.7"}) as ws:
            hello = ws.receive_json()["data"]
            assert hello == {"path": "remote", "same_network": True, "local_url": "http://192.168.1.20:8780/"}
        with c.websocket_connect("/ws", headers={"cf-ray": "1", "cf-connecting-ip": "198.51.100.9"}) as ws:
            assert ws.receive_json()["data"] == {"path": "remote"}  # elsewhere on the internet: no offer
