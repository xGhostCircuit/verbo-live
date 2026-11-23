"""API keys for the paid engines: kept on this computer only, never in settings.json, logs, exports or installers.

Mac: the login Keychain (account "churchtranslate", service "<provider>-api-key"), the same entry the owner's
`security add-generic-password` command creates. The key is passed to `security` on its standard input, never on the
command line (other programs can read command lines). Elsewhere (Windows: code only, not yet run there) a private
file in the app data folder, like the Cloudflare tunnel token. Keys are write-only for the operator screens: only
"saved" and the last 4 characters are ever shown.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

from churchtranslate.paths import data_dir

Provider = Literal["openai", "anthropic"]
ACCOUNT = "churchtranslate"
_KEY = re.compile(r"^[A-Za-z0-9_\-]{20,300}$")


def service(provider: Provider) -> str:
    return f"{provider}-api-key"


def _use_keychain() -> bool:
    return sys.platform == "darwin" and os.environ.get("CT_SECRETS_BACKEND") != "file"  # tests: file only


def _file(provider: Provider) -> Path:
    d = data_dir() / "secrets"
    d.mkdir(exist_ok=True)
    with contextlib.suppress(OSError):
        d.chmod(0o700)
    return d / service(provider)


def valid(key: str) -> bool:
    return bool(_KEY.match(key.strip()))


def _from_installer(provider: Provider) -> None:
    """A private church edition's installer may carry that church's API keys (never the Free edition, never
    git). Each key is copied ONCE into this computer's Keychain / private key file; if the operator later
    removes it, it is not copied again (same rule as the church tunnel token)."""
    from churchtranslate.install import resource  # noqa: PLC0415

    bundled = resource("paid_keys", f"{provider}.key")
    done = data_dir() / f"{service(provider)}.installed"
    if bundled is None or not bundled.is_file() or done.exists():
        return
    key = bundled.read_text().strip()
    if valid(key):
        with contextlib.suppress(ValueError, RuntimeError):
            save(provider, key)
    done.write_text("copied once from the installer\n")


def load(provider: Provider) -> str | None:
    key = _load(provider)
    if key is None:
        _from_installer(provider)
        key = _load(provider)
    return key


def _load(provider: Provider) -> str | None:
    if _use_keychain():
        r = subprocess.run(["security", "find-generic-password", "-a", ACCOUNT, "-s", service(provider), "-w"],
                           capture_output=True, text=True, check=False)  # fmt: skip
        key = r.stdout.strip()
        return key or None if r.returncode == 0 else None
    p = _file(provider)
    return (p.read_text().strip() or None) if p.exists() else None


def save(provider: Provider, key: str) -> None:
    key = key.strip()
    if not valid(key):
        raise ValueError("That does not look like an API key (letters, numbers, - and _ only).")
    if _use_keychain():
        # `security -i` reads its commands from stdin: the key never appears in the process list
        cmd = f'add-generic-password -U -a {ACCOUNT} -s {service(provider)} -w "{key}"\n'
        r = subprocess.run(["security", "-i"], input=cmd, capture_output=True, text=True, check=False)
        if r.returncode != 0 or _load(provider) != key:
            raise RuntimeError("The key could not be saved in the Keychain.")
        return
    p = _file(provider)
    p.write_text(key)
    with contextlib.suppress(OSError):
        p.chmod(0o600)


def remove(provider: Provider) -> None:
    if _use_keychain():
        subprocess.run(["security", "delete-generic-password", "-a", ACCOUNT, "-s", service(provider)],
                       capture_output=True, check=False)  # fmt: skip
        return
    _file(provider).unlink(missing_ok=True)


def describe(provider: Provider) -> dict[str, object]:
    """What the operator screens may know about a key: whether it is saved and its last 4 characters."""
    key = load(provider)
    return {"saved": key is not None, "ends_with": key[-4:] if key else None}
