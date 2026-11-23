#!/bin/zsh
# Release a new version of Verbo Live (owner 2026-11-20). One command:
#   scripts/release/release.sh 0.2.1 --notes notes.txt [--notes-ru notes_ru.txt] [--channels free,<church>]
#                                     [--full] [--draft] [--dry-run]
# 1. checks: clean git, all tests (scripts/check.sh)          4. signs the update for each channel (Keychain key)
# 2. writes the version everywhere, commits + tags it         5. uploads to the public GitHub project: the update,
# 3. builds the update (and with --full, or when the            the channel files and (with --full) the FREE
#    Python parts changed, all 6 installers)                    installers only. Church installers never go up.
# Channels left out keep their previous version (hold a church back). --dry-run does everything but upload/commit.
# --draft: the release stays a draft on GitHub (nobody gets it) until you click Publish there.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$ROOT/backend/.venv/bin/python"
V="${1:-}"; shift || true
CHANNELS="$(cd "$(dirname "$0")/../.." && python3 -c "import json,glob;print(','.join(sorted(json.load(open(p))['edition'] for p in glob.glob('editions/*/edition.json'))))")"; NOTES=""; NOTES_RU=""; FULL=0; DRY=0; DRAFT=()
while (( $# )); do
  case "$1" in
    --channels) CHANNELS="$2"; shift 2;; --notes) NOTES="$2"; shift 2;; --notes-ru) NOTES_RU="$2"; shift 2;;
    --full) FULL=1; shift;; --dry-run) DRY=1; shift;; --draft) DRAFT=(--draft); shift;; *) echo "unknown option $1"; exit 2;;
  esac
done
[[ "$V" =~ '^[0-9]+\.[0-9]+\.[0-9]+$' ]] || { echo "usage: release.sh X.Y.Z --notes notes.txt [...]"; exit 2; }
[[ -n "$NOTES" && -f "$NOTES" ]] || { echo "write what is new in a text file and pass --notes FILE"; exit 2; }
REPO_FILE="$ROOT/scripts/release/github_repo.txt"
REPO="$(cat "$REPO_FILE" 2>/dev/null || true)"
(( DRY )) || [[ -n "$REPO" ]] || { echo "GitHub project not linked yet ($REPO_FILE)"; exit 2; }
cd "$ROOT"
(( DRY )) || [[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]] || { echo "commit or set aside changes first"; exit 2; }

echo "== 1 checks"
scripts/check.sh >/dev/null || { echo "checks failed: nothing released"; exit 1; }
echo "== 2 version $V"
"$PY" scripts/release/set_version.py "$V"
(cd apps/web && npm run build >/dev/null)
PREV=(.cache/release/v*(N/))
LAST="$(print -l -- "${PREV[@]}" | sort -V | grep -v "/v$V\$" | tail -1 || true)"
if [[ -n "$LAST" && -f "$LAST/commit" ]] && ! git diff --quiet "$(cat "$LAST/commit")" -- backend/uv.lock 2>/dev/null; then
  echo "   Python parts changed since $(basename "$LAST"): full installers needed"; FULL=1
fi
if (( FULL )); then
  echo "== 3 all 6 installers"
  # an && list does not stop set -e: a failed build used to carry on and ship the OLD installers (2026-11-23)
  scripts/package/build_mac.sh && scripts/package/build_windows.sh && scripts/package/publish.sh \
    || { echo "STOP: installer build failed: nothing released"; exit 1; }
fi
echo "== 4 update + signed channel files"
BASE="https://github.com/${REPO:-OWNER/REPO}/releases/download/v$V"
MAC_PKG="ChurchTranslate-Pro-$V-free-mac.pkg"; WIN_ZIP="ChurchTranslate-Pro-$V-free-windows.zip"
EXTRA=(); OPT=()
[[ -n "$NOTES_RU" ]] && OPT+=(--notes-ru "$NOTES_RU")
[[ -n "$LAST" ]] && OPT+=(--carry "$LAST")
(( FULL )) && EXTRA=(--installer-mac "$BASE/$MAC_PKG" --installer-windows "$BASE/$WIN_ZIP")
"$PY" scripts/release/make_update.py "$V" --url-base "$BASE" --channels "$CHANNELS" --notes "$NOTES" \
  "${OPT[@]}" "${EXTRA[@]}"
OUT=".cache/release/v$V"
git rev-parse HEAD > "$OUT/commit" 2>/dev/null || true
FILES=("$OUT"/verbo-app-$V.zip "$OUT"/latest-*.json "$OUT"/latest-*.json.sig)
if (( FULL )); then FILES+=("editions/free/mac/$MAC_PKG" "editions/free/windows/$WIN_ZIP"); fi
# never a church installer, key, token or Bible: only these names may go up
for f in "${FILES[@]}"; do
  case "$(basename "$f")" in
    verbo-app-*.zip|latest-*.json|latest-*.json.sig|ChurchTranslate-Pro-*-free-mac.pkg|ChurchTranslate-Pro-*-free-windows.zip) ;;
    *) echo "STOP: $f may not be published"; exit 1;;
  esac
  [[ "$f" != editions/* || "$f" == editions/free/* ]] || { echo "STOP: church file $f"; exit 1; }
  sz=$(stat -f %z "$f"); (( sz < 2040109465 )) || { echo "STOP: $f is over 1.9 GB (GitHub limit 2 GB)"; exit 1; }
done
if (( DRY )); then
  echo "== dry run: would commit + tag v$V and upload to ${REPO:-<GitHub project>}:"; printf '   %s\n' "${FILES[@]}"
  exit 0
fi
echo "== 5 commit, tag, upload"
git add VERSION backend/churchtranslate/_version.py backend/pyproject.toml apps/web/package.json \
  apps/desktop/src-tauri/Cargo.toml apps/desktop/src-tauri/tauri.conf.json
git commit -q -m "release: v$V" || true
git tag -f "release-v$V"
gh release create "v$V" "${FILES[@]}" --repo "$REPO" --title "Verbo Live $V" --notes-file "$NOTES" "${DRAFT[@]}"
echo "released v$V. Channels: $CHANNELS"
