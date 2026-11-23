"""Step 18: an installed copy (CT_RESOURCES set by its launcher) uses its own parts; the project folder is as before."""

import json

from churchtranslate import install
from churchtranslate.bible import importer
from churchtranslate.bible.english import imported_db
from churchtranslate.listener import tunnel
from churchtranslate.models.location import use_project_model_cache
from churchtranslate.settings.store import SettingsStore


def _resources(tmp_path, monkeypatch, edition=None):
    r = tmp_path / "Resources"
    r.mkdir()
    if edition is not None:
        (r / "edition.json").write_text(json.dumps(edition))
    monkeypatch.setenv("CT_RESOURCES", str(r))
    return r


def test_without_an_installed_copy_nothing_changes(monkeypatch, tmp_path):
    monkeypatch.delenv("CT_RESOURCES", raising=False)
    assert install.resources_dir() is None and install.edition_defaults() == {}
    s = SettingsStore(tmp_path / "s.json").settings
    assert s.listener.enabled is False and s.remote.hostname == ""
    env: dict[str, str] = {}
    assert use_project_model_cache(tmp_path / "no-project", env) is None and env == {}


def test_a_church_copy_starts_with_its_internet_address_and_phones_on(tmp_path, monkeypatch):
    _resources(
        tmp_path,
        monkeypatch,
        {
            "edition": "example-church",
            "church_name": "Example Church",
            "defaults": {
                "listener": {"enabled": True},
                "remote": {"enabled": True, "mode": "named", "hostname": "church.example.org"},
            },
        },
    )
    s = SettingsStore(tmp_path / "s.json").settings
    assert s.listener.enabled and s.remote.enabled and s.remote.mode == "named"
    assert s.remote.hostname == "church.example.org"
    assert s.general.interface_language == "en"  # always English unless the operator changes it


def test_edition_defaults_apply_only_on_the_first_start(tmp_path, monkeypatch):
    _resources(tmp_path, monkeypatch, {"defaults": {"listener": {"enabled": True}}})
    st = SettingsStore(tmp_path / "s.json")
    st.update({"listener": {"enabled": False}})  # the operator turned phones off
    assert SettingsStore(tmp_path / "s.json").settings.listener.enabled is False


def test_a_newer_church_installer_turns_precision_on_once(tmp_path, monkeypatch):
    """Owner 2026-11-22: Precision (cloud_chain) runs automatically on partner church and Grace, also on computers already
    set up; phones/internet settings stay as the operator left them; the operator can change it back afterwards."""
    old = {"defaults": {"listener": {"enabled": True}}}
    r = _resources(tmp_path, monkeypatch, old)
    st = SettingsStore(tmp_path / "s.json")
    st.update({"listener": {"enabled": False}})
    assert st.settings.paid_ai.engine == "local"
    new = {"defaults_version": 2, "defaults": {"listener": {"enabled": True},
           "paid_ai": {"engine": "cloud_chain", "monthly_limit_usd": 1000.0}}}  # fmt: skip
    (r / "edition.json").write_text(json.dumps(new))
    st = SettingsStore(tmp_path / "s.json")
    assert st.settings.paid_ai.engine == "cloud_chain" and st.settings.paid_ai.monthly_limit_usd == 1000.0
    assert st.settings.listener.enabled is False  # only the paid AI section is set again
    st.update({"paid_ai": {"engine": "openai_voice"}})  # the operator chooses Instant
    assert SettingsStore(tmp_path / "s.json").settings.paid_ai.engine == "openai_voice"  # applied once only


def test_a_new_church_computer_starts_with_precision(tmp_path, monkeypatch):
    _resources(tmp_path, monkeypatch, {"defaults_version": 2, "defaults": {"paid_ai": {"engine": "cloud_chain"}}})
    assert SettingsStore(tmp_path / "s.json").settings.paid_ai.engine == "cloud_chain"
    assert json.loads((tmp_path / "edition_defaults.json").read_text())["version"] == 2


def test_installed_copy_keeps_models_in_its_data_folder(tmp_path, monkeypatch):
    _resources(tmp_path, monkeypatch)
    env = {"CT_RESOURCES": str(tmp_path / "Resources")}
    cache = use_project_model_cache(tmp_path / "Resources", env)
    assert cache is not None and cache.is_dir() and cache.parts[-2:] == ("models", "cache")
    assert env["HF_HUB_CACHE"] == str(cache)


def test_installed_copy_uses_its_own_cloudflared(tmp_path, monkeypatch):
    r = _resources(tmp_path, monkeypatch)
    (r / "bin").mkdir()
    exe = r / "bin" / "cloudflared"
    exe.write_text("")
    monkeypatch.setattr(tunnel.shutil, "which", lambda _n: None)
    monkeypatch.setattr(tunnel.sys, "platform", "darwin")
    assert tunnel.find_cloudflared() == str(exe)


def test_installed_church_copy_brings_its_esv_already_imported(tmp_path, monkeypatch):
    r = _resources(tmp_path, monkeypatch)
    (r / "bible").mkdir()
    (r / "bible" / "imported_esv.sqlite").write_bytes(b"db")
    assert not imported_db("esv").exists()
    assert importer.auto_import_esv() == "copied from the installed app"
    assert imported_db("esv").read_bytes() == b"db"
    assert importer.auto_import_esv() == "already imported"


def test_a_church_installer_token_is_copied_once_and_stays_removed(tmp_path, monkeypatch):
    r = _resources(tmp_path, monkeypatch)
    (r / "cloudflare.token").write_text("TEST-TOKEN-NOT-REAL\n")
    assert tunnel.load_token() == "TEST-TOKEN-NOT-REAL"
    assert tunnel.token_path().read_text() == "TEST-TOKEN-NOT-REAL"
    tunnel.clear_token()  # the operator removed it in Settings
    assert tunnel.load_token() is None  # not brought back from the installer


def test_no_token_without_an_installer_token(tmp_path, monkeypatch):
    _resources(tmp_path, monkeypatch)
    assert tunnel.load_token() is None
