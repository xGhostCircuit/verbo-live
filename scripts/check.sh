#!/usr/bin/env bash
# Runs every local quality gate. Same commands CI will run.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/backend"
# macOS may flag venv files "hidden"; Python then ignores the editable-install .pth (package not importable).
[[ "$(uname)" == "Darwin" ]] && chflags -R nohidden .venv 2>/dev/null || true
uv run ruff check churchtranslate tests
uv run ruff format --check churchtranslate tests
uv run pyright
uv run pytest -q "$@"
# Dependency vulnerability audit (runtime deps only)
uv export --no-dev --no-hashes --no-emit-project --format requirements-txt -q > "${TMPDIR:-/tmp}/ct-req.txt"
# not --strict: en-core-web-sm (spaCy English model) is not on PyPI, so it cannot be audited; it is still reported
uvx -q --python 3.12 pip-audit -r "${TMPDIR:-/tmp}/ct-req.txt"
cd "$root/apps/web"
npx tsc -b
npx eslint src
npx vitest run
npx vite build
npm audit --omit=dev
