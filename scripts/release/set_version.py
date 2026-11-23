"""Write one version everywhere: VERSION, backend _version.py + pyproject, web package.json, desktop app.
usage: python3 scripts/release/set_version.py 0.2.1"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(v: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", v):
        sys.exit("version must look like 0.2.1")
    (ROOT / "VERSION").write_text(v + "\n")
    (ROOT / "backend/churchtranslate/_version.py").write_text(
        '"""The app\'s version. scripts/release/set_version.py writes it from the VERSION file at the project root."""'
        f'\n\n__version__ = "{v}"\n'
    )
    for rel, pat, rep in [
        ("backend/pyproject.toml", r'(?m)^version = "[^"]+"', f'version = "{v}"'),
        ("apps/desktop/src-tauri/Cargo.toml", r'(?m)^version = "[^"]+"', f'version = "{v}"'),
        ("apps/desktop/src-tauri/tauri.conf.json", r'"version":\s*"[^"]+"', f'"version": "{v}"'),
        ("apps/web/package.json", r'"version":\s*"[^"]+"', f'"version": "{v}"'),
    ]:
        p = ROOT / rel
        s, n = re.subn(pat, rep, p.read_text(), count=1)
        if n != 1:
            sys.exit(f"version not found in {rel}")
        p.write_text(s)
    print("version", v)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
