#!/usr/bin/env bash
# macOS (Apple Silicon) developer setup. Installs nothing system-wide; requires uv, Node 20+, ffmpeg.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
[[ "$(uname -m)" == "arm64" ]] || { echo "Apple Silicon required for MLX acceleration."; exit 1; }
for t in uv node npm ffmpeg; do command -v "$t" >/dev/null || { echo "Missing $t (brew install $t)"; exit 1; }; done
cd "$root/backend" && uv sync && chflags -R nohidden .venv  # see docs: hidden .pth files are ignored by Python
cd "$root/apps/web" && npm ci && npm run build
echo "Done. Start with: cd backend && uv run python -m churchtranslate serve"
echo "First session downloads the Whisper model (~1.6 GB for large-v3-turbo) into ~/.cache/huggingface."
