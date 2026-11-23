# Windows developer setup (step 16). Prefer the test kit: scripts\windows\Run-Test-Kit.cmd (see WINDOWS.md).
# Keeps Python, packages and models on the project drive; never touches the Mac's backend\.venv.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root "backend\.venv-windows"
$env:UV_CACHE_DIR = Join-Path $root ".uv-cache-windows"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root ".uv-python-windows"
$env:CT_DATA_DIR = Join-Path $root "data\windows-app"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "Missing uv: winget install --id=astral-sh.uv -e" }
$cuda = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if (-not $cuda) { Write-Warning "nvidia-smi not found: no NVIDIA acceleration." }
Push-Location "$root\backend"
if ($cuda) { uv sync --extra cuda } else { uv sync }
Pop-Location
Write-Host "Done. Start with: cd backend; uv run python -m churchtranslate serve"
