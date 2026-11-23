# ChurchTranslate Windows test kit (step 16). Run it from the project drive plugged into the Windows PC:
#   double-click scripts\windows\Run-Test-Kit.cmd
# Everything it downloads stays on this drive (Python, packages, AI models, llama.cpp); nothing is installed into
# Windows except uv if it is missing (you are asked first). Nothing is sent anywhere: the report is saved on the drive
# in data\windows-reports\. Plug the drive back into the Mac afterwards and tell Claude.
param(
    [switch]$Quick,        # checks only, no downloads or speed tests
    [switch]$NoDownload,   # never download models (measure only what is already here)
    [switch]$Serve         # at the end, start the operator app for a hands-on check
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$backend = Join-Path $root "backend"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$reports = Join-Path $root "data\windows-reports\$stamp"
New-Item -ItemType Directory -Force -Path $reports | Out-Null
Start-Transcript -Path (Join-Path $reports "kit-log.txt") | Out-Null

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Ask($question) {
    $a = Read-Host "$question [y/N]"
    return $a -match '^(y|yes|д|да)$'
}

# Keep everything on the drive, separate from the Mac's files (.venv on the drive belongs to the Mac).
$env:UV_PROJECT_ENVIRONMENT = Join-Path $backend ".venv-windows"
$env:UV_CACHE_DIR = Join-Path $root ".uv-cache-windows"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root ".uv-python-windows"
$env:CT_DATA_DIR = Join-Path $root "data\windows-app"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force -Path (Join-Path $root "models\cache") | Out-Null  # AI models stay on the drive

Step "1/6 Tools"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv (the Python tool this project uses) is not installed."
    if (-not (Ask "Install uv with winget now?")) { throw "uv is needed. Install it from https://docs.astral.sh/uv/ and run the kit again." }
    winget install --id=astral-sh.uv -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv was installed but is not found yet: close this window and run the kit again." }
}
uv --version
if (-not (Test-Path (Join-Path $root "apps\web\dist\index.html"))) {
    Write-Warning "The operator screens (apps\web\dist) are missing: build them on the Mac first (npm run build)."
}

Step "2/6 NVIDIA graphics card"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    $old = Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    if (Test-Path $old) { $smi = Get-Item $old }
}
$hasNvidia = $false
if ($smi) {
    & $smi.Source 2>&1 | Tee-Object -FilePath (Join-Path $reports "nvidia-smi.txt")
    $hasNvidia = ($LASTEXITCODE -eq 0)
} else {
    Write-Warning "nvidia-smi not found: no NVIDIA driver. The kit continues on the processor (slow)."
}

Step "3/6 Python packages (first time: a few minutes)"
Push-Location $backend
try {
    if ($hasNvidia) { uv sync --extra cuda } else { uv sync }
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed (see the log above)." }

    Step "4/6 Quick check"
    uv run python -m churchtranslate doctor --quick --out (Join-Path $reports "report-quick.json")

    if (-not $Quick) {
        $download = $false
        if (-not $NoDownload) {
            Write-Host ""
            Write-Host "The speed test needs the recommended AI models for this PC (speech recognition ~1.6 GB,"
            Write-Host "translation 6-21 GB depending on the graphics card, llama.cpp engine ~0.7 GB, voice ~0.1 GB)."
            Write-Host "Already downloaded files are skipped; downloads resume if interrupted."
            $download = Ask "Download what is missing now?"
        }
        Step "5/6 Speed test (speech recognition, translation, Russian voice)"
        $docArgs = @("run", "python", "-m", "churchtranslate", "doctor", "--out", (Join-Path $reports "report.json"))
        if ($download) { $docArgs += "--download" }
        $sermon = Get-ChildItem (Join-Path $root "data\sermons") -Filter *.wav -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($sermon) { $docArgs += @("--audio", $sermon.FullName); Write-Host "Real sermon recording for the speech test: $($sermon.Name)" }
        & uv @docArgs
    }

    Step "6/6 Automatic tests"
    uv run pytest -m "not model" -q -p no:cacheprovider 2>&1 | Tee-Object -FilePath (Join-Path $reports "pytest.txt")
} finally {
    Pop-Location
}

$llamaLog = Join-Path $env:CT_DATA_DIR "llama-server.log"
if (Test-Path $llamaLog) { Copy-Item $llamaLog $reports }
Write-Host ""
Write-Host "Done. Reports are in: $reports" -ForegroundColor Green
Write-Host "Plug the drive back into the Mac and tell Claude: 'the Windows test kit ran'."
if ($Serve) {
    Write-Host "Starting the operator app (close this window to stop it)…"
    Push-Location $backend
    uv run python -m churchtranslate serve
    Pop-Location
}
Stop-Transcript | Out-Null
