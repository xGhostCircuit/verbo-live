#!/bin/zsh
# Build the Mac installers (step 18): one .pkg installer per church edition, each a complete, offline app (its own Python,
# AI engine, screens and cloudflared). Usage: scripts/package/build_mac.sh [edition ...]   (default: all three)
#
# Everything is built on an APFS disk image ON THE PROJECT DRIVE (.cache/package/build.sparseimage, mounted at
# /Volumes/CTBuild): the drive itself is exFAT (no symlinks, ._ files) and nothing may be written to the laptop.
# Nothing is installed on this Mac: the result is only the .pkg files in editions/<church>/mac/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
D="${CT_DRIVE_PROJECT:-$ROOT}"            # where .cache lives (the main project folder on the drive)
export UV_CACHE_DIR="$D/.cache/uv" TMPDIR="$D/.cache/tmp/" npm_config_cache="$D/.cache/npm" CARGO_HOME="$D/.cache/cargo"
export UV_PYTHON_INSTALL_DIR=/Volumes/CTBuild/pythons UV_NO_MODIFY_PATH=1 PATH="/opt/homebrew/opt/rustup/bin:$PATH"
# default: every edition folder with an edition.json (the public project has only "free")
if (( $# )); then EDITIONS=("$@"); else EDITIONS=("$ROOT"/editions/*/edition.json(N:h:t)); fi
VERSION="$(python3 -c "import json;print(json.load(open('$ROOT/apps/desktop/src-tauri/tauri.conf.json'))['version'])")"
CLOUDFLARED_VERSION=2026.10.7

IMG="$D/.cache/package/build.sparseimage"
mkdir -p "$D/.cache/package/dl"
[[ -f "$IMG" ]] || hdiutil create -size 120g -fs APFS -type SPARSE -volname CTBuild "$IMG" >/dev/null
[[ -d /Volumes/CTBuild ]] || hdiutil attach -nobrowse "$IMG" >/dev/null
B=/Volumes/CTBuild/mac
mkdir -p "$B"

echo "== 1/6 Python runtime + AI engine (offline, from the lock file)"
uv python install --no-bin cpython-3.12-macos-aarch64-none >/dev/null
PY_SRC="$(ls -d /Volumes/CTBuild/pythons/cpython-3.12*-macos-aarch64-none | grep -v -- '-3.12-macos' | head -1)"
# rebuilt whenever the package list or Python changes (2026-11-20: before, a new package was silently left out)
# Song hint helper (macOS sound classifier, suggest only): built here so every Mac edition has it
SA="$ROOT/backend/churchtranslate/audio/macos"
swiftc -O -o "$SA/sa_stream" "$SA/sa_stream.swift"
(cd "$ROOT/backend" && uv export --frozen --no-dev --no-hashes --no-emit-project --format requirements-txt) > "$B/requirements.new"
print -r -- "$(basename "$PY_SRC")" >> "$B/requirements.new"
if [[ ! -f "$B/runtime.done" ]] || ! cmp -s "$B/requirements.new" "$B/requirements.txt"; then
  rm -f "$B/runtime.done"
  rm -rf "$B/runtime" && cp -R "$PY_SRC" "$B/runtime"
  mv "$B/requirements.new" "$B/requirements.txt"
  grep -v '^cpython-' "$B/requirements.txt" > "$B/requirements.pip"
  uv pip install --python "$B/runtime/bin/python3" --break-system-packages -r "$B/requirements.pip"
  "$B/runtime/bin/python3" -m compileall -q "$B/runtime/lib/python3.12" >/dev/null || true
  touch "$B/runtime.done"
fi
rm -f "$B/requirements.new"
# which Python parts this installer carries: an update needing other parts asks for the full installer
RUNTIME_ID="$(shasum -a 256 "$B/requirements.txt" | cut -c1-16)"
mkdir -p "$D/.cache/package"; print -r -- "$RUNTIME_ID" > "$D/.cache/package/runtime_id-mac"

echo "== 2/6 Operator screens"
(cd "$ROOT/apps/web" && npm run build >/dev/null)

echo "== 3/6 cloudflared (internet listening; Apache-2.0)"
CF="$D/.cache/package/dl/cloudflared-darwin-arm64-$CLOUDFLARED_VERSION"
if [[ ! -f "$CF" ]]; then
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/download/$CLOUDFLARED_VERSION/cloudflared-darwin-arm64.tgz" | tar -xzO > "$CF"
fi

echo "== 4/6 Desktop app (Tauri)"
[[ -x "$ROOT/apps/desktop/node_modules/.bin/tauri" ]] || (cd "$ROOT/apps/desktop" && npm ci >/dev/null)
(cd "$ROOT/apps/desktop" && npx tauri build --bundles app >/dev/null)
APP_SRC="$ROOT/apps/desktop/src-tauri/target/release/bundle/macos/ChurchTranslate Pro.app"

for E in $EDITIONS; do
  echo "== 5/6 $E: app with its parts"
  S="$B/stage-$E"; rm -rf "$S"; mkdir -p "$S"
  APP="$S/ChurchTranslate Pro.app"; cp -R "$APP_SRC" "$APP"
  R="$APP/Contents/Resources"
  cp -cR "$B/runtime" "$R/runtime"                      # APFS clone: no extra space
  mkdir -p "$R/backend" "$R/bin"
  rsync -a --exclude __pycache__ --exclude '._*' "$ROOT/backend/churchtranslate" "$R/backend/"
  cp "$ROOT/backend/pyproject.toml" "$ROOT/backend/ct_boot.py" "$R/backend/"
  # the app reads <Resources>/data: Russian Synodal + KJV Bibles, verse numbering, church-word lists (2026-12-07:
  # missing before, so sessions could not start on an installed copy)
  mkdir -p "$R/data"
  rsync -a --exclude '._*' "$ROOT/data/bible" "$ROOT/data/glossary" "$R/data/"
  print -r -- "$RUNTIME_ID" > "$R/runtime_id"
  rsync -a --exclude '._*' "$ROOT/apps/web/dist/" "$R/web/"
  cp "$CF" "$R/bin/cloudflared" && chmod +x "$R/bin/cloudflared"
  # the church's defaults only (no tunnel ids, never a token)
  python3 -c "import json,sys;e=json.load(open(sys.argv[1]));json.dump({k:e[k] for k in ('edition','update_channel','church_name','defaults','defaults_version') if k in e},open(sys.argv[2],'w'),indent=1)" \
    "$ROOT/editions/$E/edition.json" "$R/edition.json"
  # a private church edition may carry its tunnel token (git-ignored editions/<church>/cloudflare.token; never Free)
  TOK="$D/editions/$E/cloudflare.token"
  if [[ "$E" != free && -s "$TOK" ]]; then cp "$TOK" "$R/cloudflare.token"; fi
  # owner 2026-11-20: private church installers carry the paid AI keys, read from THIS Mac's Keychain at build
  # time (never written to the project, never printed); the app copies them once into the church computer's
  # Keychain / key file. The Free edition NEVER gets a key.
  if [[ "$E" != free ]]; then
    mkdir -p "$R/paid_keys"; chmod 700 "$R/paid_keys"
    for PROV in openai anthropic; do
      if K="$(security find-generic-password -a churchtranslate -s "$PROV-api-key" -w 2>/dev/null)" && [[ -n "$K" ]]; then
        (umask 077; print -rn -- "$K" > "$R/paid_keys/$PROV.key"); echo "   $E: $PROV key included"
      else
        echo "   $E: WARNING no $PROV key in this Mac's Keychain — installer has none"
      fi
    done
    unset K
  fi
  if [[ "$E" == free && -e "$R/paid_keys" ]]; then echo "STOP: Free edition must not carry keys"; exit 1; fi
  # church editions: the church's ESV, imported here (the church computer needs no PDF tools); never the free one
  ESV="$(print -l "$D/editions/$E/mac/"*[Ee][Ss][Vv]*.pdf(N) | grep -v '/\._' | head -1 || true)"  # none: normal
  if [[ -n "$ESV" && "$E" != free ]]; then
    T="$D/.cache/package/esv-$E"; rm -rf "$T"; mkdir -p "$T"
    (cd "$ROOT/backend" && CT_DATA_DIR="$T" uv run --no-sync python -m churchtranslate import-bible "$ESV" --edition esv \
      --permission "the church's own copy (owner, 2026-11-13)" | head -1)
    mkdir -p "$R/bible" && cp "$T/bible/imported_esv.sqlite" "$R/bible/"
  fi
  find "$APP" -name '._*' -delete
  codesign --force --deep --sign - "$APP" 2>/dev/null   # ad-hoc (no paid Apple certificate): see docs/DISTRIBUTION.md

  echo "== 6/6 $E: installer (.pkg: the standard Mac installer window)"
  P="$B/pkg-$E"; rm -rf "$P"; mkdir -p "$P/root" "$P/scripts" "$P/res"
  ditto "$APP" "$P/root/ChurchTranslate Pro.app"
  cp "$ROOT/scripts/package/mac/postinstall" "$P/scripts/postinstall"; chmod +x "$P/scripts/postinstall"
  pkgbuild --analyze --root "$P/root" "$P/components.plist" >/dev/null
  plutil -replace 0.BundleIsRelocatable -bool NO "$P/components.plist"   # always /Applications, never "updates" a copy elsewhere
  pkgbuild --quiet --root "$P/root" --component-plist "$P/components.plist" --install-location /Applications \
    --scripts "$P/scripts" --identifier com.verbolive.churchtranslate --version "$VERSION" "$P/app.pkg"
  CHURCH="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('church_name') or 'Free edition')" "$R/edition.json")"
  for f in welcome conclusion; do
    sed "s/{CHURCH}/$CHURCH/g; s/{VERSION}/$VERSION/g" "$ROOT/scripts/package/mac/$f.html" > "$P/res/$f.html"
  done
  sed "s/{CHURCH}/$CHURCH/g; s/{VERSION}/$VERSION/g" "$ROOT/scripts/package/mac/distribution.xml" > "$P/distribution.xml"
  OUT="$D/editions/$E/mac/ChurchTranslate-Pro-$VERSION-$E-mac.pkg"
  rm -f "$OUT" "$D/editions/$E/mac/"*.dmg(N) "$D/editions/$E/mac/Install AI models from the drive.command"(N)
  productbuild --quiet --distribution "$P/distribution.xml" --resources "$P/res" --package-path "$P" "$B/$E.pkg"
  cp "$B/$E.pkg" "$OUT"
  echo "   $OUT ($(du -h "$OUT" | cut -f1))"
done
echo DONE
