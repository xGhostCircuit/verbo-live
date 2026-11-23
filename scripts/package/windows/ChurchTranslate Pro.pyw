"""ChurchTranslate Pro (installed Windows copy): the Start-menu and desktop shortcuts run this with pythonw.exe.
It tells the app where its parts are (this folder), then opens it in its own window (churchtranslate/launcher.py)."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("CT_RESOURCES", str(ROOT))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(ROOT / "backend"))
os.chdir(ROOT / "backend")
import ct_boot  # noqa: E402 - picks the installed copy or a verified update (owner 2026-11-20)

ct_boot.prepare()
if sys.stdout is None:  # pythonw: no console; keep stray prints from failing
    sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115

from churchtranslate.launcher import run  # noqa: E402

sys.exit(run())
