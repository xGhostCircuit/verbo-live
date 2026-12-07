"""In-app updates (owner 2026-11-20). TEST FIXTURES: a throw-away signing key and a local web server stand in for
the owner's key and GitHub — these are not real releases."""

from __future__ import annotations

import base64
import hashlib
import http.server
import importlib.util
import io
import json
import sys
import threading
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from churchtranslate import update
from churchtranslate._version import __version__
from churchtranslate.update import UpdateError, Updater, safe_extract, verify_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ct_boot

KEY = Ed25519PrivateKey.generate()
PUB = base64.b64encode(KEY.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
NEXT = "9.9.9"  # always newer than the running version


def sign(raw: bytes, signer: Ed25519PrivateKey = KEY) -> str:
    return base64.b64encode(signer.sign(raw)).decode()


def package(version: str = NEXT, extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("backend/churchtranslate/__init__.py", "")
        z.writestr("backend/churchtranslate/_version.py", f'__version__ = "{version}"\n')
        z.writestr("web/index.html", "<html></html>")
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return buf.getvalue()


def manifest(pkg: bytes, url: str, channel: str = "free", version: str = NEXT, **more) -> bytes:
    m = {"format": 1, "channel": channel, "version": version, "published": "2026-11-20T10:00:00Z",
         "expires": "2099-01-01T00:00:00Z", "notes": "Test release (fixture).",
         "app": {"url": url, "sha256": hashlib.sha256(pkg).hexdigest(), "size": len(pkg)}, **more}  # fmt: skip
    return json.dumps(m).encode()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """An installed Free copy: CT_RESOURCES with edition.json + runtime_id, the test key trusted."""
    res = tmp_path / "res"
    res.mkdir()
    (res / "edition.json").write_text(json.dumps({"edition": "free"}))
    (res / "runtime_id").write_text("rt-mac-1")
    monkeypatch.setenv("CT_RESOURCES", str(res))
    monkeypatch.setenv("CT_UPDATE_TEST_KEY", PUB)
    monkeypatch.delenv("CT_CODE_DIR", raising=False)
    return res


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A local web server for the feed (stands in for GitHub Releases)."""
    root = tmp_path / "feed"
    root.mkdir()

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, format, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setenv("CT_UPDATE_FEED", base)
    yield root, base
    srv.shutdown()


def publish(root: Path, base: str, pkg: bytes, channel: str = "free", **more) -> None:
    (root / "verbo-app.zip").write_bytes(pkg)
    raw = manifest(pkg, f"{base}/verbo-app.zip", channel=channel, **more)
    (root / f"latest-{channel}.json").write_bytes(raw)
    (root / f"latest-{channel}.json.sig").write_text(sign(raw))


# ------------------------------------------------------------------------------------------- the signed manifest
def test_signed_manifest_for_this_edition_is_accepted(installed):
    raw = manifest(package(), "https://example.org/a.zip")
    m = verify_manifest(raw, sign(raw), "free", __version__, None)
    assert m["version"] == NEXT and m["newer"]


@pytest.mark.parametrize(
    ("change", "why"),
    [("unsigned", "not signed"), ("other_key", "not signed"), ("tampered", "not signed"),
     ("channel", "another edition"), ("http", "secure"), ("replay", "older")],
)  # fmt: skip
def test_bad_manifests_are_refused(installed, monkeypatch, change, why):
    monkeypatch.delenv("CT_UPDATE_FEED", raising=False)
    raw = manifest(package(), "https://example.org/a.zip")
    sig, last = sign(raw), None
    if change == "unsigned":
        sig = base64.b64encode(b"x" * 64).decode()
    elif change == "other_key":
        sig = sign(raw, Ed25519PrivateKey.generate())
    elif change == "tampered":
        raw = raw.replace(b"Test release", b"Evil release")
    elif change == "channel":
        raw = manifest(package(), "https://example.org/a.zip", channel="church-edition")
        sig = sign(raw)
    elif change == "http":
        raw = manifest(package(), "http://example.org/a.zip")
        sig = sign(raw)
    elif change == "replay":
        last = "2026-12-01T00:00:00Z"
    with pytest.raises(UpdateError, match=why):
        verify_manifest(raw, sig, "free", __version__, last)


def test_same_or_older_version_is_not_offered(installed):
    raw = manifest(package(__version__), "https://example.org/a.zip", version=__version__)
    assert not verify_manifest(raw, sign(raw), "free", __version__, None)["newer"]


@pytest.mark.parametrize(
    "bad",
    ["../evil.py", "/etc/evil", "runtime/python3", "backend\\..\\x"],
)
def test_unsafe_packages_are_refused(tmp_path, bad):
    p = tmp_path / "p.zip"
    p.write_bytes(package(extra={bad: b"x"}))
    with pytest.raises(UpdateError, match="unsafe"):
        safe_extract(p, tmp_path / "out", NEXT)


def test_package_must_be_the_version_it_claims(tmp_path):
    p = tmp_path / "p.zip"
    p.write_bytes(package("9.9.8"))
    with pytest.raises(UpdateError, match="does not match"):
        safe_extract(p, tmp_path / "out", NEXT)


# ------------------------------------------------------------------------------------------- check + install
def test_check_install_and_next_start_runs_the_new_version(installed, server, isolated_data_dir):
    root, base = server
    publish(root, base, package())
    u = Updater()
    s = u.check()
    assert s["available"]["version"] == NEXT and not s["available"]["needs_installer"]
    assert s["error"] is None
    (isolated_data_dir / "settings.json").write_text("{}")
    s = u.install()
    assert s["phase"] == "ready"
    new = isolated_data_dir / "app" / "versions" / NEXT
    assert (new / ".ok").is_file() and (new / "web" / "index.html").is_file()
    assert (isolated_data_dir / "backups" / f"before-{NEXT}" / "settings.json").is_file()
    cur = json.loads((isolated_data_dir / "app" / "current.json").read_text())
    assert cur["version"] == NEXT and cur["pending"]
    base_dir = installed / "base"
    (base_dir / "churchtranslate").mkdir(parents=True)
    (base_dir / "churchtranslate" / "_version.py").write_text(f'__version__ = "{__version__}"\n')
    assert ct_boot.choose(isolated_data_dir, base_dir) == new  # the next start runs the update


def test_damaged_download_changes_nothing(installed, server, isolated_data_dir):
    root, base = server
    publish(root, base, package())
    (root / "verbo-app.zip").write_bytes(package(extra={"web/x.js": b"changed"}))  # not what was signed
    u = Updater()
    u.check()
    with pytest.raises(UpdateError, match=r"larger|damaged"):
        u.install()
    assert not (isolated_data_dir / "app" / "current.json").exists()
    assert not (isolated_data_dir / "app" / "versions" / NEXT).exists()


def test_update_is_refused_during_a_service(installed, server):
    root, base = server
    publish(root, base, package())
    u = Updater(is_busy=lambda: "A service is running: update after you stop the session.")
    u.check()  # looking is fine
    assert u.status()["available"]
    for act in (u.install, u.restart):
        with pytest.raises(UpdateError, match="service is running"):
            act()
    assert not update.RESTART.is_set()


def test_new_python_parts_need_the_full_installer(installed, server):
    root, base = server
    publish(root, base, package())
    raw = manifest(package(), f"{base}/verbo-app.zip")
    m = json.loads(raw)
    m["app"]["runtime"] = {"mac": "rt-mac-2", "windows": "rt-win-2"}
    m["installer"] = {"mac": "https://example.org/Verbo-Live-mac.pkg"}
    raw = json.dumps(m).encode()
    (root / "latest-free.json").write_bytes(raw)
    (root / "latest-free.json.sig").write_text(sign(raw))
    u = Updater()
    s = u.check()
    assert s["available"]["needs_installer"]
    with pytest.raises(UpdateError, match="full installer"):
        u.install()


def test_offline_check_fails_quietly(installed, monkeypatch):
    monkeypatch.setenv("CT_UPDATE_FEED", "http://127.0.0.1:9")  # nothing listens there
    s = Updater().check()
    assert s["available"] is None and "internet" in s["error"]


def test_developer_copy_and_unset_feed_do_not_check(monkeypatch):
    monkeypatch.delenv("CT_RESOURCES", raising=False)
    s = Updater().check()
    assert s["off"] and s["channel"] is None


# ------------------------------------------------------------------------------------------- start-up + roll-back
def _version_dir(data: Path, v: str) -> Path:
    d = data / "app" / "versions" / v
    (d / "backend" / "churchtranslate").mkdir(parents=True)
    (d / ".ok").write_text("verified\n")
    return d


def _base(tmp_path: Path, v: str) -> Path:
    b = tmp_path / "base"
    (b / "churchtranslate").mkdir(parents=True)
    (b / "churchtranslate" / "_version.py").write_text(f'__version__ = "{v}"\n')
    return b


def _current(data: Path, **state) -> None:
    (data / "app" / "current.json").write_text(json.dumps(state))


def test_an_update_that_never_starts_well_rolls_back_by_itself(tmp_path):
    data, base = tmp_path / "d", _base(tmp_path, "0.2.0")
    new = _version_dir(data, "0.2.1")
    _current(data, version="0.2.1", previous=None, pending=True, attempts=0)
    assert ct_boot.choose(data, base) == new  # 1st start
    assert ct_boot.choose(data, base) == new  # 2nd start (still not confirmed)
    assert ct_boot.choose(data, base) is None  # 3rd: back to the installed copy
    cur = json.loads((data / "app" / "current.json").read_text())
    assert "0.2.1" in cur["bad"] and cur["rolled_back"] == "0.2.1"
    assert ct_boot.choose(data, base) is None  # and it stays back


def test_a_newer_full_installer_wins_over_an_older_update(tmp_path):
    data = tmp_path / "d"
    _version_dir(data, "0.2.1")
    _current(data, version="0.2.1", previous=None, pending=False)
    assert ct_boot.choose(data, _base(tmp_path, "0.3.0")) is None


def test_go_back_returns_to_the_previous_version(tmp_path, monkeypatch, isolated_data_dir):
    run = _version_dir(isolated_data_dir, __version__)
    monkeypatch.setenv("CT_CODE_DIR", str(run))
    _current(isolated_data_dir, version=__version__, previous=None, pending=True)
    u = Updater()
    u.confirm_started()
    assert not json.loads((isolated_data_dir / "app" / "current.json").read_text())["pending"]
    u.go_back()
    cur = json.loads((isolated_data_dir / "app" / "current.json").read_text())
    assert cur["version"] is None and __version__ in cur["bad"]


def test_a_church_edition_reads_its_meaningless_public_channel(installed):
    """The update feed is public (GitHub): a church's update files carry an id, never the church's name."""
    (installed / "edition.json").write_text(json.dumps({"edition": "some-church", "update_channel": "c-0123abcd"}))
    assert update.channel() == "c-0123abcd"
    (installed / "edition.json").write_text(json.dumps({"edition": "some-church"}))
    assert update.channel() == "some-church"  # older installers: the edition name, as before


def test_church_editions_publish_under_an_id_and_updates_name_no_church():
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("make_update_t", root / "scripts" / "release" / "make_update.py")
    assert spec and spec.loader
    mu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mu)
    for edition, public in mu.PUBLIC.items():
        assert public == "free" if edition == "free" else (public.startswith("c-") and edition not in public)
    words = root / "scripts" / "public" / "private_words.txt"  # private project only (never exported)
    if words.is_file():
        first = words.read_text().split("\n")[0].strip()
        assert mu.PRIVATE_TEXT.search(f"live service at {first.title()}".encode())
    assert not mu.PRIVATE_TEXT.search(b"saved by grace")
