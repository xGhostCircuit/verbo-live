"""An installed copy of the app (step 18).

The launcher of an installed copy (the Mac app, or the Windows shortcut) sets CT_RESOURCES to the folder that holds
the app's own parts:  web/ (operator screens), bin/ (cloudflared), bible/ (a church's own ESV,
private church editions only), edition.json (the church's defaults).  When CT_RESOURCES is not set the app
runs from the project folder as before (development, and this Mac's working setup), and nothing here changes anything.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def resources_dir() -> Path | None:
    p = os.environ.get("CT_RESOURCES")
    return Path(p) if p and Path(p).is_dir() else None


def resource(*parts: str) -> Path | None:
    r = resources_dir()
    return r.joinpath(*parts) if r else None


def code_dir() -> Path | None:
    """The updated version running now (data folder app/versions/<v>/, chosen by ct_boot.py), or None."""
    p = os.environ.get("CT_CODE_DIR")
    return Path(p) if p and Path(p).is_dir() else None


def web_dir() -> Path | None:
    """The operator screens: the running update's own web/ first, else the installed copy's."""
    c = code_dir()
    if c is not None and (c / "web" / "index.html").is_file():
        return c / "web"
    return resource("web")


def edition() -> dict[str, Any] | None:
    """The church edition this copy was built for (edition.json), or None."""
    f = resource("edition.json")
    if f is None or not f.is_file():
        return None
    try:
        data = json.loads(f.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        log.error("edition.json unreadable: %s", exc)
        return None
    return data if isinstance(data, dict) else None


# Sections a NEWER installer of the same church may set again on a computer that is already set up (once per
# defaults_version). Owner 2026-11-22: "make Precision the main version that runs automatically on partner church, Grace".
# Only these sections: phones, internet address etc. stay as the operator left them.
UPGRADE_SECTIONS = ("paid_ai",)


def edition_defaults_version() -> int:
    """Raised in edition.json when a church's defaults change for computers already set up (1 = never)."""
    e = edition()
    v = e.get("defaults_version", 1) if e else 1
    return v if isinstance(v, int) else 1


def edition_defaults() -> dict[str, Any]:
    """Settings this church starts with (first start only; the operator can change all of them)."""
    e = edition()
    d = e.get("defaults") if e else None
    return d if isinstance(d, dict) else {}
