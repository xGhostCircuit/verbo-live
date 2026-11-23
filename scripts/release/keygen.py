"""One-time setup: the owner's update signing keys (Ed25519), main + spare.

The PRIVATE keys go into this Mac's login Keychain only (service verbo-update-signing-key / -spare), never into the
project, git or an installer. The PUBLIC keys are written into backend/churchtranslate/update/__init__.py, so every
installer built afterwards trusts only updates signed on this Mac. If the main key is ever lost, the spare signs.
`--backup <file>` writes both private keys into one passphrase-protected file (keep it OFF this drive, e.g. on a
USB stick at home): without a key, users must reinstall with a full installer.

usage: python3 scripts/release/keygen.py            (creates the keys once; refuses if they exist)
       python3 scripts/release/keygen.py --backup ~/Desktop/verbo-signing-backup.pem
"""

import base64
import getpass
import re
import subprocess
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = "verbo-live"
SERVICES = ("verbo-update-signing-key", "verbo-update-signing-key-spare")
CODE = ROOT / "backend/churchtranslate/update/__init__.py"


def keychain_get(service: str) -> str | None:
    r = subprocess.run(["security", "find-generic-password", "-a", ACCOUNT, "-s", service, "-w"],
                       capture_output=True, text=True, check=False)  # fmt: skip
    return r.stdout.strip() or None if r.returncode == 0 else None


def keychain_put(service: str, secret: str) -> None:
    cmd = f'add-generic-password -a {ACCOUNT} -s {service} -w "{secret}"\n'  # via stdin: never on a command line
    r = subprocess.run(["security", "-i"], input=cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0 or keychain_get(service) != secret:
        sys.exit(f"could not save {service} in the Keychain")


def private_key(service: str) -> Ed25519PrivateKey:
    raw = keychain_get(service)
    if not raw:
        sys.exit(f"no {service} in this Mac's Keychain: run scripts/release/keygen.py first")
    return Ed25519PrivateKey.from_private_bytes(base64.b64decode(raw))


def public_b64(k: Ed25519PrivateKey) -> str:
    raw = k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw).decode()


def create() -> None:
    if any(keychain_get(s) for s in SERVICES):
        sys.exit("signing keys already exist in this Keychain: refusing to replace them")
    pubs = []
    for s in SERVICES:
        k = Ed25519PrivateKey.generate()
        raw = k.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                              serialization.NoEncryption())  # fmt: skip
        keychain_put(s, base64.b64encode(raw).decode())
        pubs.append(public_b64(k))
    text = CODE.read_text()
    keys = "".join(f'    "{p}",\n' for p in pubs)
    text, n = re.subn(r"PUBLIC_KEYS: list\[str\] = \[[^\]]*\]", f"PUBLIC_KEYS: list[str] = [\n{keys}]", text, count=1)
    if n != 1:
        sys.exit("PUBLIC_KEYS not found in update/__init__.py")
    CODE.write_text(text)
    print("signing keys created in the Keychain; public keys written into the app:")
    for p in pubs:
        print("  ", p)


def backup(path: str) -> None:
    pw = getpass.getpass("Passphrase for the backup file (write it down, keep it safe): ").encode()
    if len(pw) < 12 or pw != getpass.getpass("Same passphrase again: ").encode():
        sys.exit("passphrases differ or are shorter than 12 characters")
    out = b""
    for s in SERVICES:
        out += private_key(s).private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                            serialization.BestAvailableEncryption(pw))  # fmt: skip
    Path(path).expanduser().write_bytes(out)
    print("backup written:", path)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--backup":
        backup(sys.argv[2])
    elif len(sys.argv) == 1:
        create()
    else:
        sys.exit(__doc__)
