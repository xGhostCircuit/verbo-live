#!/bin/zsh
# Copy the finished installers into the owner's folder "Software Verbo Live " (owner 2026-11-14), one folder per
# church with Mac/ and Windows/. Run after build_mac.sh / build_windows.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
D="${CT_DRIVE_PROJECT:-$ROOT}"
OUT="$D/Software Verbo Live "            # the trailing space is part of the folder's name
for E in "$ROOT"/editions/*/edition.json(N:h:t); do
  # folder name: the church's name from edition.json ("Free" for the free edition)
  NAME="$(python3 -c "import json,sys;n=json.load(open(sys.argv[1])).get('church_name');print((n or 'Free').replace(' Church','') if n and n.startswith('First') else (n or 'Free'))" "$ROOT/editions/$E/edition.json")"
  for OS in mac windows; do
    DIR="$OUT/$NAME/${(C)OS}"
    mkdir -p "$DIR"
    for f in "$D/editions/$E/$OS/"ChurchTranslate-Pro-*.(pkg|zip)(N); do
      rm -f "$DIR"/ChurchTranslate-Pro-*.(pkg|dmg|zip)(N)   # replace an older version (or the old disk image)
      cp "$f" "$DIR/" && echo "$DIR/${f:t}"
    done
    GUIDE="How to set up free and paid AI.txt"   # owner 2026-11-19: free + paid setup guide next to every installer
    if [[ $OS == mac ]]; then
      rm -f "$DIR/Install AI models from the drive.command"
      cp "$ROOT/scripts/package/mac/Read me first.txt" "$DIR/"
      cp "$ROOT/scripts/package/$GUIDE" "$DIR/"
    else
      sed 's/$/\r/' "$ROOT/scripts/package/windows/Read me first.txt" > "$DIR/Read me first.txt"
      sed 's/$/\r/' "$ROOT/scripts/package/$GUIDE" > "$DIR/$GUIDE"
    fi
  done
done
find "$OUT" -name '._*' -delete 2>/dev/null || true
