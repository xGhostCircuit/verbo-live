"""Atomic, corruption-tolerant settings persistence with schema migrations."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from churchtranslate.install import UPGRADE_SECTIONS, edition_defaults, edition_defaults_version
from churchtranslate.paths import data_dir
from churchtranslate.settings.schema import SETTINGS_SCHEMA_VERSION, AppSettings

log = logging.getLogger(__name__)

# version N -> function upgrading a raw dict from N to N+1
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def migrate(raw: dict[str, Any]) -> dict[str, Any]:
    version = int(raw.get("schema_version", 1))
    if version > SETTINGS_SCHEMA_VERSION:
        raise ValueError(f"Settings were written by a newer version (schema {version}).")
    while version < SETTINGS_SCHEMA_VERSION:
        raw = MIGRATIONS[version](raw)
        version += 1
        raw["schema_version"] = version
    return raw


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_dir() / "settings.json"
        self.backup_path = self.path.with_suffix(".json.bak")
        self.backups_dir = self.path.parent / "settings_backups"
        self.recovered_from_corruption = False
        self.edition_marker = self.path.parent / "edition_defaults.json"
        first = not self.path.exists()
        self._settings = self._load()
        self._edition_upgrade(first)

    def _edition_upgrade(self, first: bool) -> None:
        """A newer church installer may set its UPGRADE_SECTIONS once on a computer already set up (defaults_version).
        First start: the edition defaults were just used, so only the version is recorded."""
        want = edition_defaults_version()
        try:
            done = int(json.loads(self.edition_marker.read_text("utf-8")).get("version", 1))
        except (OSError, ValueError, AttributeError):
            done = 1
        if want <= done:
            return
        patch = {k: v for k, v in edition_defaults().items() if k in UPGRADE_SECTIONS and isinstance(v, dict)}
        if patch and not first:
            try:
                self.update(patch)
                log.info("Church defaults %d applied: %s", want, ", ".join(patch))
            except (ValueError, ValidationError, OSError):
                log.exception("Church defaults %d could not be applied", want)
                return
        try:
            self.edition_marker.parent.mkdir(parents=True, exist_ok=True)
            self.edition_marker.write_text(json.dumps({"version": want}), "utf-8")
        except OSError:
            log.warning("Could not record the church defaults version", exc_info=True)

    @property
    def settings(self) -> AppSettings:
        return self._settings

    def _read(self, p: Path) -> AppSettings:
        return AppSettings.model_validate(migrate(json.loads(p.read_text("utf-8"))))

    def _load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings.model_validate(edition_defaults())  # first start of an installed church copy
        try:
            return self._read(self.path)
        except (ValueError, ValidationError, OSError) as exc:
            log.error("Settings file unreadable (%s); trying backup", exc)
            self.recovered_from_corruption = True
            corrupt = self.path.with_suffix(".json.corrupt")
            shutil.copy2(self.path, corrupt)
            if self.backup_path.exists():
                try:
                    return self._read(self.backup_path)
                except (ValueError, ValidationError, OSError):
                    log.error("Backup settings also unreadable; using defaults")
            return AppSettings()

    def save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            shutil.copy2(self.path, self.backup_path)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".settings-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(settings.model_dump_json(indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self._settings = settings

    def update(self, patch: dict[str, Any]) -> AppSettings:
        """Validate a partial update against the full schema, then persist atomically."""
        merged = deep_merge(self._settings.model_dump(mode="json"), patch)
        merged["schema_version"] = SETTINGS_SCHEMA_VERSION
        new = AppSettings.model_validate(merged)
        self.save(new)
        return new

    def reset(self, section: str | None = None) -> AppSettings:
        defaults = AppSettings()
        if section is None:
            new = defaults
        else:
            if section not in AppSettings.model_fields or section == "schema_version":
                raise KeyError(section)
            new = self._settings.model_copy(update={section: getattr(defaults, section)})
        self.save(new)
        return new

    # ------------------------------------------------------------ backups, import / export (step 14)
    KEEP_BACKUPS = 30

    def export(self) -> dict[str, Any]:
        """Everything in settings.json. Holds no secrets: the Cloudflare tunnel token lives in its own private file
        (listener/tunnel.py) and is never part of settings."""
        return {"app": "ChurchTranslate Pro", "kind": "settings", "exported_at": time.strftime("%Y-%m-%d %H:%M"),
                "settings": self._settings.model_dump(mode="json")}  # fmt: skip

    def snapshot(self, reason: str) -> str:
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in reason)[:40] or "manual"
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}.json"
        n = 1
        while (self.backups_dir / name).exists():
            n += 1
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}-{n}.json"
        (self.backups_dir / name).write_text(json.dumps(self.export(), indent=2, ensure_ascii=False), "utf-8")
        for old in self.list_backups()[self.KEEP_BACKUPS :]:
            (self.backups_dir / old["name"]).unlink(missing_ok=True)
        return name

    def list_backups(self) -> list[dict[str, Any]]:
        if not self.backups_dir.is_dir():
            return []
        out = []
        for p in sorted(self.backups_dir.glob("*.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True):
            out.append({"name": p.name, "bytes": p.stat().st_size, "at": time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))})  # fmt: skip
        return out

    @staticmethod
    def parse(doc: dict[str, Any]) -> AppSettings:
        """An exported file ({"settings": {...}}) or a bare settings object -> validated, migrated settings."""
        raw = doc.get("settings", doc) if isinstance(doc, dict) else None
        if not isinstance(raw, dict):
            raise ValueError("This is not a ChurchTranslate settings file.")
        return AppSettings.model_validate(migrate(dict(raw)))

    def replace_all(self, doc: dict[str, Any], reason: str) -> tuple[AppSettings, str]:
        """Import / restore: validate first (nothing changes if invalid), keep a backup of the current settings."""
        new = self.parse(doc)
        before = self.snapshot(f"before-{reason}")
        self.save(new)
        return new, before

    def restore(self, name: str) -> tuple[AppSettings, str]:
        p = self.backups_dir / Path(name).name
        if not p.is_file():
            raise FileNotFoundError(name)
        return self.replace_all(json.loads(p.read_text("utf-8")), "restore")
