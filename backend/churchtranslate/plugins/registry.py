"""Plugins (step 14, PL1): discovered, validated, shown — and code is never run.

A plugin is a folder in <data dir>/plugins/<id>/ with a plugin.json manifest:

    {"id": "baptist-terms", "name": "...", "version": "1.0.0", "kind": "glossary", "author": "...",
     "description": "...", "permissions": ["glossary.write"],
     "files": {"terms.csv": "<sha256>"}}

Every listed file must exist and match its SHA-256; unlisted files are reported. This version runs NO plugin
code of any kind (no import, no subprocess): code kinds (asr, translation, voice, …) are listed as "cannot run in
this version". Data kinds that the app already knows how to use safely can be used by the operator, explicitly:
"glossary" = a CSV merged through the normal glossary import (all-or-nothing, versioned, restorable).
Each action is written to <data dir>/plugins/plugins.log.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from churchtranslate.paths import data_dir

CODE_KINDS = ("asr", "translation", "voice", "bible", "language", "renderer", "transport", "hardware",
              "diagnostics", "integration", "mixer")  # fmt: skip
DATA_KINDS = ("glossary",)
PERMISSIONS = {
    "glossary.write": "Add or change glossary terms (versioned; can be restored)",
    "audio.read": "Hear the sermon audio",
    "transcript.read": "Read the English transcript",
    "translation.read": "Read the Russian translation",
    "network": "Use the internet",
    "files": "Read or write files on this computer",
    "hardware": "Control connected audio hardware",
}
ALLOWED_DATA_PERMS = {"glossary": {"glossary.write"}}
MAX_FILE_BYTES = 5_000_000


class Manifest(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$")
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(pattern=r"^\d+\.\d+(\.\d+)?$")
    kind: Literal[CODE_KINDS + DATA_KINDS]  # type: ignore[valid-type]
    author: str = Field(default="", max_length=120)
    description: str = Field(default="", max_length=1000)
    permissions: list[str] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)  # relative path -> sha256

    @field_validator("permissions")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        unknown = [p for p in v if p not in PERMISSIONS]
        if unknown:
            raise ValueError(f"unknown permissions: {', '.join(unknown)}")
        return v

    @field_validator("files")
    @classmethod
    def _safe(cls, v: dict[str, str]) -> dict[str, str]:
        for name, digest in v.items():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or not name:
                raise ValueError(f"unsafe file path: {name}")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"not a SHA-256: {name}")
        return v


def plugins_dir() -> Path:
    return data_dir() / "plugins"


def log(action: str, plugin_id: str, detail: str = "") -> None:
    plugins_dir().mkdir(parents=True, exist_ok=True)
    line = json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "plugin": plugin_id, "action": action,
                       "detail": detail}, ensure_ascii=False)  # fmt: skip
    with (plugins_dir() / "plugins.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_log(limit: int = 100) -> list[dict[str, Any]]:
    p = plugins_dir() / "plugins.log"
    if not p.exists():
        return []
    lines = p.read_text("utf-8").splitlines()[-limit:]
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect(folder: Path) -> dict[str, Any]:
    """Everything the operator needs to judge a plugin. Never imports or executes anything from the folder."""
    info: dict[str, Any] = {"folder": folder.name, "problems": [], "usable": False, "runs_code": False}
    mf = folder / "plugin.json"
    if not mf.is_file():
        info["problems"].append("No plugin.json manifest.")
        return info
    try:
        m = Manifest.model_validate_json(mf.read_text("utf-8"))
    except (ValidationError, ValueError, OSError) as exc:
        info["problems"].append(f"Invalid manifest: {exc}"[:500])
        return info
    info |= m.model_dump()
    info["permission_text"] = [PERMISSIONS[p] for p in m.permissions]
    if m.id != folder.name:
        info["problems"].append(f"Folder name “{folder.name}” differs from the plugin id “{m.id}”.")
    root = folder.resolve()
    for name, digest in m.files.items():
        p = (folder / name).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            info["problems"].append(f"Missing file: {name}")
        elif p.stat().st_size > MAX_FILE_BYTES:
            info["problems"].append(f"File too large: {name}")
        elif not hmac.compare_digest(_sha256(p), digest):
            info["problems"].append(f"File changed since the manifest was written (SHA-256 mismatch): {name}")
    listed = {str(Path(n)) for n in m.files} | {"plugin.json"}
    extra = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()
                   and str(p.relative_to(folder)) not in listed)  # fmt: skip
    if extra:
        info["problems"].append("Files not listed in the manifest: " + ", ".join(extra[:10]))
    if m.kind in CODE_KINDS:
        info["runs_code"] = True
        info["problems"].append("Code plugins cannot run in this version. Nothing from this plugin is executed.")
    else:
        too_much = set(m.permissions) - ALLOWED_DATA_PERMS[m.kind]
        if too_much:
            info["problems"].append(f"A {m.kind} plugin may not ask for: {', '.join(sorted(too_much))}")
        if m.kind == "glossary" and not any(n.lower().endswith(".csv") for n in m.files):
            info["problems"].append("A glossary plugin needs a .csv file.")
    info["usable"] = not info["problems"]
    return info


def discover() -> list[dict[str, Any]]:
    d = plugins_dir()
    if not d.is_dir():
        return []
    return [inspect(p) for p in sorted(d.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def use(plugin_id: str) -> dict[str, Any]:
    """Operator action on a usable data plugin. Re-checks everything first (files may have changed)."""
    from churchtranslate.glossary.store import glossary_store  # noqa: PLC0415

    folder = plugins_dir() / Path(plugin_id).name
    info = inspect(folder) if folder.is_dir() else None
    if info is None or "id" not in info:
        raise KeyError(plugin_id)
    if not info["usable"]:
        raise ValueError("; ".join(info["problems"]))
    if info["kind"] == "glossary":
        csv_name = next(n for n in info["files"] if n.lower().endswith(".csv"))
        result = glossary_store().import_csv((folder / csv_name).read_text("utf-8"))
        log("glossary import", plugin_id, json.dumps(result, ensure_ascii=False)[:500])
        return {"ok": True, "glossary": result}
    raise ValueError(f"Nothing to do for a {info['kind']} plugin.")
