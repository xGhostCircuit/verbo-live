"""The Bibles and church-word lists reach every installed copy (2026-12-07: installers and updates lacked data/,
so no session could start on an installed copy)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from churchtranslate import paths
from churchtranslate.update import safe_extract

ROOT = Path(__file__).resolve().parents[3]


def test_bundled_data_prefers_the_copy_inside_backend(tmp_path, monkeypatch):
    app = tmp_path / "app"
    (app / "backend" / "churchtranslate").mkdir(parents=True)
    (app / "data" / "glossary").mkdir(parents=True)
    (app / "data" / "glossary" / "x.json").write_text("installer")
    fake = app / "backend" / "churchtranslate" / "paths.py"
    monkeypatch.setattr(paths, "__file__", str(fake))
    assert paths.bundled_data("glossary", "x.json").read_text() == "installer"  # installer layout
    (app / "backend" / "data" / "glossary").mkdir(parents=True)
    (app / "backend" / "data" / "glossary" / "x.json").write_text("update")
    assert paths.bundled_data("glossary", "x.json").read_text() == "update"  # an update's own copy wins


def test_update_package_carries_the_data_and_installed_copies_accept_it(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_update", ROOT / "scripts" / "release" / "make_update.py")
    assert spec and spec.loader
    mu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mu)
    fake_root = tmp_path / "root"
    (fake_root / "backend" / "churchtranslate").mkdir(parents=True)
    (fake_root / "backend" / "churchtranslate" / "_version.py").write_text('__version__ = "9.9.9"\n')
    (fake_root / "apps" / "web" / "dist").mkdir(parents=True)
    (fake_root / "apps" / "web" / "dist" / "index.html").write_text("<html></html>")
    for sub in ("bible", "glossary"):
        src = ROOT / "data" / sub
        for f in src.rglob("*"):
            if f.is_file() and not f.name.startswith("._"):
                d = fake_root / "data" / sub / f.relative_to(src)
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(f.read_bytes())
    monkeypatch.setattr(mu, "ROOT", fake_root)
    out = tmp_path / "out"
    out.mkdir()
    z = mu.build_zip("9.9.9", out)
    dest = tmp_path / "installed"
    safe_extract(z, dest, "9.9.9")  # what a 0.2.0 copy runs: only backend/ and web/ are allowed
    assert (dest / "backend" / "data" / "glossary" / "en_ru_starter.json").is_file()
    assert (dest / "backend" / "data" / "bible" / "synodal" / "russyn_vpl.txt").is_file()
    assert (dest / "backend" / "data" / "bible" / "english" / "kjv" / "eng-kjv_vpl.txt").is_file()


def test_both_installers_copy_the_data():
    for script, dest in (("build_mac.sh", '"$R/data/"'), ("build_windows.sh", '"$A/data/"')):
        text = (ROOT / "scripts" / "package" / script).read_text()
        assert f'"$ROOT/data/bible" "$ROOT/data/glossary" {dest}' in text, script


def test_both_installers_keep_the_church_update_channel_id():
    for script in ("build_mac.sh", "build_windows.sh"):
        text = (ROOT / "scripts" / "package" / script).read_text()
        assert "('edition','update_channel','church_name','defaults','defaults_version')" in text, script
