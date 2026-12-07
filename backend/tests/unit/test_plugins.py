"""Plugins (step 14): manifest + SHA-256 checks; code plugins never run; glossary packs import via the glossary."""

from __future__ import annotations

import hashlib
import json

import pytest

import churchtranslate.plugins.registry as reg


@pytest.fixture
def pdir(tmp_path, monkeypatch):
    monkeypatch.setattr(reg, "data_dir", lambda: tmp_path)
    return tmp_path / "plugins"


def make(pdir, pid, kind="glossary", files=None, perms=("glossary.write",), **extra):
    d = pdir / pid
    d.mkdir(parents=True)
    files = files if files is not None else {"terms.csv": "en,ru\nSunday school,воскресная школа\n"}
    for name, body in files.items():
        (d / name).write_bytes(body.encode())  # exact bytes: write_text would turn \n into \r\n on Windows
    m = {"id": pid, "name": pid.title(), "version": "1.0.0", "kind": kind, "permissions": list(perms),
         "files": {n: hashlib.sha256(b.encode()).hexdigest() for n, b in files.items()}} | extra  # fmt: skip
    (d / "plugin.json").write_text(json.dumps(m), "utf-8")
    return d


def test_valid_glossary_pack_is_usable(pdir):
    make(pdir, "baptist-terms")
    [p] = reg.discover()
    assert p["usable"] and not p["runs_code"] and p["permission_text"][0].startswith("Add or change glossary")


def test_code_plugins_are_listed_but_never_usable_and_never_imported(pdir):
    d = make(pdir, "evil-asr", kind="asr", files={"plugin.py": "raise SystemExit('ran!')\n"}, perms=("audio.read",))
    [p] = reg.discover()
    assert p["runs_code"] and not p["usable"]
    assert any("cannot run in this version" in x for x in p["problems"])
    with pytest.raises(ValueError, match="cannot run"):
        reg.use("evil-asr")
    assert (d / "plugin.py").exists()  # we only read it to hash it


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: (d / "terms.csv").write_text("en,ru\nx,y\n"), "SHA-256 mismatch"),
        (lambda d: (d / "extra.py").write_text("print(1)"), "not listed in the manifest"),
        (lambda d: (d / "terms.csv").unlink(), "Missing file"),
    ],
)
def test_tampering_is_detected(pdir, change, problem):
    change(make(pdir, "pack"))
    [p] = reg.discover()
    assert not p["usable"] and any(problem in x for x in p["problems"])


def test_bad_manifests_are_refused(pdir):
    make(pdir, "net", perms=("glossary.write", "network"))
    make(pdir, "weird", perms=("root",))
    d = make(pdir, "escape", files={})
    (d / "plugin.json").write_text(json.dumps(json.loads((d / "plugin.json").read_text())
                                              | {"files": {"../../settings.json": "0" * 64}}))  # fmt: skip
    by = {p["folder"]: p for p in reg.discover()}
    assert any("may not ask for: network" in x for x in by["net"]["problems"])
    assert any("unknown permissions" in x for x in by["weird"]["problems"])
    assert any("unsafe file path" in x for x in by["escape"]["problems"])
    assert not any(p["usable"] for p in by.values())


def test_using_a_glossary_pack_merges_terms_and_logs(pdir, tmp_path, monkeypatch):
    from churchtranslate.glossary import store as gstore  # noqa: PLC0415

    g = gstore.GlossaryStore(tmp_path / "glossary.sqlite")
    monkeypatch.setattr(gstore, "glossary_store", lambda: g)
    make(pdir, "pack")
    before = g.version()
    out = reg.use("pack")
    assert out["ok"] and g.version() == before + 1
    assert any(t.en == "Sunday school" and t.ru == "воскресная школа" for t in g.current()[1])
    assert reg.read_log()[0]["action"] == "glossary import"
    with pytest.raises(KeyError):
        reg.use("nope")
