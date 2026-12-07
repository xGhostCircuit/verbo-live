"""Build and sign one update: verbo-app-<v>.zip (backend code + operator screens, no secrets) and, per channel,
latest-<channel>.json + .sig signed with the owner's key from this Mac's Keychain.

Channels not released this time keep their previous manifest (--carry <previous release folder>): this is how a
church is held back (owner 2026-11-20: separate channel per church).

usage: python3 scripts/release/make_update.py 0.2.1 --url-base https://github.com/<user>/<repo>/releases/download/v0.2.1
         [--channels free,<church>,...]  (default: every edition) [--notes notes.txt] [--notes-ru notes_ru.txt]
         [--carry .cache/release/v0.2.0] [--installer-mac URL] [--installer-windows URL] [--out DIR]
         [--key-file FILE]   (tests only: a throw-away key instead of the Keychain)
"""

import argparse
import base64
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keygen import SERVICES, private_key

ROOT = Path(__file__).resolve().parents[2]
_EDITIONS = [json.loads(p.read_text()) for p in (ROOT / "editions").glob("*/edition.json")]
CHANNELS = tuple(sorted(e["edition"] for e in _EDITIONS))
# the name on the public feed: church editions use their meaningless update_channel id, never the church's name
PUBLIC = {e["edition"]: e.get("update_channel") or e["edition"] for e in _EDITIONS}
# the update is public: no church, person or PC name inside it (owner 2026-12-07). The words live in
# scripts/public/private_words.txt, which only the private project has (never exported).
_WORDS = ROOT / "scripts/public/private_words.txt"
_LIST = [w.strip() for w in _WORDS.read_text().splitlines() if w.strip()] if _WORDS.is_file() else []
PRIVATE_TEXT = re.compile("|".join(re.escape(w) for w in _LIST).encode() or rb"(?!)", re.I)
FORBIDDEN = re.compile(r"(paid_keys|cloudflare\.token|\.key$|\.pem$|imported_esv|\.sqlite$|\.env$)", re.I)


def build_zip(version: str, out: Path) -> Path:
    code = ROOT / "backend/churchtranslate"
    web = ROOT / "apps/web/dist"
    ver = re.search(r'__version__ = "([^"]+)"', (code / "_version.py").read_text())
    if not ver or ver.group(1) != version:
        sys.exit(f"backend version is not {version}: run set_version.py first")
    if not (web / "index.html").is_file():
        sys.exit("operator screens not built: cd apps/web && npm run build")
    z = out / f"verbo-app-{version}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        # Bibles + church-word lists go inside backend/ (0.2.0 copies accept only backend/ + web/): bundled_data
        shipped = (("backend/data/bible", ROOT / "data/bible"), ("backend/data/glossary", ROOT / "data/glossary"))
        for top, src in (("backend/churchtranslate", code), ("web", web), *shipped):
            for f in sorted(src.rglob("*")):
                rel = f.relative_to(src)
                if f.is_dir() or "__pycache__" in rel.parts or f.name.startswith("._") or f.name == ".DS_Store":
                    continue
                if FORBIDDEN.search(f.name):
                    sys.exit(f"refusing to package a private-looking file: {f}")
                if f.is_symlink():
                    sys.exit(f"refusing to package a link: {f}")
                if PRIVATE_TEXT.search(f.read_bytes()):
                    sys.exit(f"refusing to package a file that names a church or person: {f}")
                zf.write(f, f"{top}/{rel.as_posix()}")
    return z


def runtime_ids() -> dict[str, str]:
    ids = {}
    for os_key in ("mac", "windows"):
        f = ROOT / f".cache/package/runtime_id-{os_key}"
        if f.is_file():
            ids[os_key] = f.read_text().strip()
    return ids


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("version")
    a.add_argument("--url-base", required=True)
    a.add_argument("--channels", default=",".join(CHANNELS))
    a.add_argument("--notes", default="")
    a.add_argument("--notes-ru", default="")
    a.add_argument("--carry", default="")
    a.add_argument("--installer-mac", default="")
    a.add_argument("--installer-windows", default="")
    a.add_argument("--out", default="")
    a.add_argument("--key-file", default="")
    args = a.parse_args()
    v = args.version
    out = Path(args.out or ROOT / f".cache/release/v{v}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    key = (Ed25519PrivateKey.from_private_bytes(base64.b64decode(Path(args.key_file).read_text().strip()))
           if args.key_file else private_key(SERVICES[0]))  # fmt: skip
    z = build_zip(v, out)
    data = z.read_bytes()
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    notes = Path(args.notes).read_text() if args.notes else ""
    notes_ru = Path(args.notes_ru).read_text() if args.notes_ru else ""
    chosen = [c for c in args.channels.split(",") if c]
    for c in chosen:
        if c not in CHANNELS:
            sys.exit(f"unknown channel {c}")
        pub = PUBLIC[c]
        m = {"format": 1, "channel": pub, "version": v, "published": now.isoformat().replace("+00:00", "Z"),
             "expires": (now + dt.timedelta(days=365)).isoformat().replace("+00:00", "Z"),
             "notes": notes, "notes_ru": notes_ru,
             "app": {"url": f"{args.url_base.rstrip('/')}/{z.name}", "sha256": hashlib.sha256(data).hexdigest(),
                     "size": len(data), "runtime": runtime_ids()}}  # fmt: skip
        if c == "free" and (args.installer_mac or args.installer_windows):
            m["installer"] = {k: u for k, u in (("mac", args.installer_mac), ("windows", args.installer_windows)) if u}
        raw = json.dumps(m, indent=1, ensure_ascii=False).encode()
        (out / f"latest-{pub}.json").write_bytes(raw)
        (out / f"latest-{pub}.json.sig").write_text(base64.b64encode(key.sign(raw)).decode())
    for c in CHANNELS:  # held back: the previous signed manifest stays as it was
        if c not in chosen and args.carry:
            for suffix in (".json", ".json.sig"):
                src = Path(args.carry) / f"latest-{PUBLIC[c]}{suffix}"
                if src.is_file():
                    shutil.copy2(src, out / src.name)
    print(f"update {v}: {z.name} ({len(data) // 1024} KB), channels {', '.join(chosen)} -> {out}")


if __name__ == "__main__":
    main()
