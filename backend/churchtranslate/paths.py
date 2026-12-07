"""Per-OS application data locations. CT_DATA_DIR overrides (used by tests)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "ChurchTranslate Pro"


def data_dir() -> Path:
    override = os.environ.get("CT_DATA_DIR")
    if override:
        p = Path(override)
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / APP_NAME
    elif sys.platform == "win32":
        p = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_NAME
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "churchtranslate-pro"
    p.mkdir(parents=True, exist_ok=True)
    return p


def bundled_data(*parts: str) -> Path:
    """A file the app ships with (Bibles, verse numbering, starter church-word lists).

    Development and installers: <project or app>/data/... . An update package may only hold backend/ and web/
    (0.2.0 copies refuse anything else), so it carries them as backend/data/... ; that copy wins when present.
    """
    backend = Path(__file__).resolve().parents[1]
    inside = backend.joinpath("data", *parts)
    return inside if inside.exists() else backend.parent.joinpath("data", *parts)
