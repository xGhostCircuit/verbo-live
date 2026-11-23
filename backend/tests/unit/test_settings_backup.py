"""Settings backup / restore / import / export (step 14)."""

from __future__ import annotations

import json

import pytest

from churchtranslate.settings.store import SettingsStore


def test_export_import_roundtrip_keeps_a_backup_of_the_previous_settings(tmp_path):
    a = SettingsStore(tmp_path / "a" / "settings.json")
    a.update({"general": {"default_session_name": "Wednesday"}, "performance": {"profile": "lightweight"}})
    doc = json.loads(json.dumps(a.export()))
    assert doc["kind"] == "settings" and "token" not in json.dumps(doc).lower()
    b = SettingsStore(tmp_path / "b" / "settings.json")
    b.update({"general": {"default_session_name": "Sunday 9am"}})
    new, before = b.replace_all(doc, "import")
    assert new.general.default_session_name == "Wednesday" and new.performance.profile == "lightweight"
    assert SettingsStore(b.path).settings.general.default_session_name == "Wednesday"  # persisted
    restored, _ = b.restore(before)
    assert restored.general.default_session_name == "Sunday 9am"


def test_invalid_import_changes_nothing(tmp_path):
    s = SettingsStore(tmp_path / "settings.json")
    s.update({"general": {"default_session_name": "Keep me"}})
    for bad in ({"settings": {"asr": {"step_s": 99}}}, {"settings": "nope"}, {"settings": {"schema_version": 999}}):
        with pytest.raises(ValueError):
            s.replace_all(bad, "import")
    assert s.settings.general.default_session_name == "Keep me" and s.list_backups() == []


def test_backups_are_listed_newest_first_and_capped(tmp_path, monkeypatch):
    s = SettingsStore(tmp_path / "settings.json")
    monkeypatch.setattr(SettingsStore, "KEEP_BACKUPS", 3)
    names = [s.snapshot("manual") for _ in range(5)]
    listed = [b["name"] for b in s.list_backups()]
    assert len(listed) == 3 and set(listed) <= set(names)
    with pytest.raises(FileNotFoundError):
        s.restore("../settings.json")
