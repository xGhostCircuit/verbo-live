#!/bin/zsh
# Build the Windows installers (step 18) ON THIS MAC: one zip per church edition with a complete, offline app for
# Windows 10/11 x64 (Windows Python, AI engine with NVIDIA CUDA libraries, screens, cloudflared) + Install.cmd.
# Windows packages are installed for Windows (uv --python-platform); nothing runs or installs on this Mac.
# Usage: scripts/package/build_windows.sh [edition ...]   (default: all three)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
D="${CT_DRIVE_PROJECT:-$ROOT}"
export UV_CACHE_DIR="$D/.cache/uv" TMPDIR="$D/.cache/tmp/" npm_config_cache="$D/.cache/npm"
export UV_PYTHON_INSTALL_DIR=/Volumes/CTBuild/pythons UV_NO_MODIFY_PATH=1
# default: every edition folder with an edition.json (the public project has only "free")
if (( $# )); then EDITIONS=("$@"); else EDITIONS=("$ROOT"/editions/*/edition.json(N:h:t)); fi
VERSION="$(python3 -c "import json;print(json.load(open('$ROOT/apps/desktop/src-tauri/tauri.conf.json'))['version'])")"
CLOUDFLARED_VERSION=2026.10.7
P="$(cd "$(dirname "$0")" && pwd)/windows"

IMG="$D/.cache/package/build.sparseimage"
[[ -d /Volumes/CTBuild ]] || hdiutil attach -nobrowse "$IMG" >/dev/null
B=/Volumes/CTBuild/windows
mkdir -p "$B" "$D/.cache/package/dl"

echo "== 1/4 Windows Python runtime + AI engine (with CUDA libraries)"
uv python install --no-bin cpython-3.12-windows-x86_64-none >/dev/null
PY_SRC="$(ls -d /Volumes/CTBuild/pythons/cpython-3.12*-windows-x86_64-none | grep -v -- '-3.12-windows' | head -1)"
# rebuilt whenever the package list or Python changes (2026-11-20: before, a new package was silently left out)
(cd "$ROOT/backend" && uv export --frozen --no-dev --extra cuda --no-hashes --no-emit-project --format requirements-txt) \
  > "$B/requirements.new"
print -r -- "$(basename "$PY_SRC")" >> "$B/requirements.new"
if [[ ! -f "$B/runtime.done" ]] || ! cmp -s "$B/requirements.new" "$B/requirements.txt"; then
  rm -f "$B/runtime.done"
  rm -rf "$B/runtime" && cp -R "$PY_SRC" "$B/runtime"
  mv "$B/requirements.new" "$B/requirements.txt"
  grep -v '^cpython-' "$B/requirements.txt" > "$B/requirements.pip"
  uv pip install --target "$B/runtime/Lib/site-packages" --python-platform x86_64-pc-windows-msvc --python-version 3.12 \
    -r "$B/requirements.pip"
  touch "$B/runtime.done"
fi
rm -f "$B/requirements.new"
RUNTIME_ID="$(shasum -a 256 "$B/requirements.txt" | cut -c1-16)"
mkdir -p "$D/.cache/package"; print -r -- "$RUNTIME_ID" > "$D/.cache/package/runtime_id-windows"

echo "== 2/4 Operator screens + cloudflared"
(cd "$ROOT/apps/web" && npm run build >/dev/null)
CF="$D/.cache/package/dl/cloudflared-windows-amd64-$CLOUDFLARED_VERSION.exe"
[[ -f "$CF" ]] || curl -fsSL -o "$CF" \
  "https://github.com/cloudflare/cloudflared/releases/download/$CLOUDFLARED_VERSION/cloudflared-windows-amd64.exe"

crlf() { sed 's/$/\r/' "$1" > "$2"; }
for E in $EDITIONS; do
  echo "== 3/4 $E: app folder"
  S="$B/stage-$E"; rm -rf "$S"; A="$S/ChurchTranslate Pro"; mkdir -p "$A/backend" "$A/bin"
  cp -cR "$B/runtime" "$A/runtime"
  rsync -a --exclude __pycache__ --exclude '._*' "$ROOT/backend/churchtranslate" "$A/backend/"
  cp "$ROOT/backend/pyproject.toml" "$ROOT/backend/ct_boot.py" "$A/backend/"
  # the app reads <app>/data: Russian Synodal + KJV Bibles, verse numbering, church-word lists (2026-12-07: missing
  # before, so sessions could not start on an installed copy)
  mkdir -p "$A/data"
  rsync -a --exclude '._*' "$ROOT/data/bible" "$ROOT/data/glossary" "$A/data/"
  print -r -- "$RUNTIME_ID" > "$A/runtime_id"
  rsync -a --exclude '._*' "$ROOT/apps/web/dist/" "$A/web/"
  cp "$CF" "$A/bin/cloudflared.exe"
  cp "$ROOT/apps/desktop/src-tauri/icons/icon.ico" "$A/app.ico"
  cp "$P/ChurchTranslate Pro.pyw" "$A/"
  python3 -c "import json,sys;e=json.load(open(sys.argv[1]));json.dump({k:e[k] for k in ('edition','update_channel','church_name','defaults','defaults_version') if k in e},open(sys.argv[2],'w'),indent=1)" \
    "$ROOT/editions/$E/edition.json" "$A/edition.json"
  # a private church edition may carry its tunnel token (git-ignored editions/<church>/cloudflare.token; never Free)
  TOK="$D/editions/$E/cloudflare.token"
  if [[ "$E" != free && -s "$TOK" ]]; then cp "$TOK" "$A/cloudflare.token"; fi
  # owner 2026-11-20: private church installers carry the paid AI keys, read from THIS Mac's Keychain at build
  # time (never written to the project, never printed); the app copies them once into the church computer's
  # Keychain / key file. The Free edition NEVER gets a key.
  if [[ "$E" != free ]]; then
    mkdir -p "$A/paid_keys"; chmod 700 "$A/paid_keys"
    for PROV in openai anthropic; do
      if K="$(security find-generic-password -a churchtranslate -s "$PROV-api-key" -w 2>/dev/null)" && [[ -n "$K" ]]; then
        (umask 077; print -rn -- "$K" > "$A/paid_keys/$PROV.key"); echo "   $E: $PROV key included"
      else
        echo "   $E: WARNING no $PROV key in this Mac's Keychain — installer has none"
      fi
    done
    unset K
  fi
  if [[ "$E" == free && -e "$A/paid_keys" ]]; then echo "STOP: Free edition must not carry keys"; exit 1; fi
  # (N): no ESV file is normal (the Free edition imports the church's own ESV on each computer)
  ESV="$(print -l "$D/editions/$E/windows/"*[Ee][Ss][Vv]*.pdf(N) | grep -v '/\._' | head -1 || true)"
  if [[ -n "$ESV" && "$E" != free ]]; then
    T="$D/.cache/package/esv-$E-win"; rm -rf "$T"; mkdir -p "$T"
    (cd "$ROOT/backend" && CT_DATA_DIR="$T" uv run --no-sync python -m churchtranslate import-bible "$ESV" --edition esv \
      --permission "the church's own copy (owner, 2026-11-13)" | head -1)
    mkdir -p "$A/bible" && cp "$T/bible/imported_esv.sqlite" "$A/bible/"
  fi
  crlf "$P/Install.ps1" "$S/Install.ps1"; crlf "$P/Install.cmd" "$S/Install.cmd"; crlf "$P/Uninstall.cmd" "$S/Uninstall.cmd"
  crlf "$P/Read me first.txt" "$S/Read me first.txt"
  find "$S" -name '._*' -delete

  echo "== 4/4 $E: zip"
  OUT="$D/editions/$E/windows/ChurchTranslate-Pro-$VERSION-$E-windows.zip"
  rm -f "$OUT" "$B/$E.zip"
  (cd "$S" && COPYFILE_DISABLE=1 zip -q -r -X "$B/$E.zip" .)
  cp "$B/$E.zip" "$OUT"
  echo "   $OUT ($(du -h "$OUT" | cut -f1))"
done
echo DONE
