# ChurchTranslate Pro - Windows installer (step 18). Copies the app for this Windows user (no administrator needed)
# and adds Start-menu and desktop shortcuts. Settings, sessions and models live in %APPDATA%\ChurchTranslate Pro.
$ErrorActionPreference = "Stop"
$src = Join-Path $PSScriptRoot "ChurchTranslate Pro"
$dst = Join-Path $env:LOCALAPPDATA "Programs\ChurchTranslate Pro"
if (-not (Test-Path (Join-Path $src "runtime\pythonw.exe"))) { throw "Unpack the whole zip first (the 'ChurchTranslate Pro' folder is missing)." }
Write-Host "Installing ChurchTranslate Pro to $dst ..."
Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dst\*" } | Stop-Process -Force
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
New-Item -ItemType Directory -Force -Path $dst | Out-Null
robocopy $src $dst /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "Copy failed (robocopy $LASTEXITCODE)" }
$shell = New-Object -ComObject WScript.Shell
$targets = @(
  (Join-Path ([Environment]::GetFolderPath("Programs")) "ChurchTranslate Pro.lnk"),
  (Join-Path ([Environment]::GetFolderPath("Desktop")) "ChurchTranslate Pro.lnk")
)
foreach ($t in $targets) {
  $l = $shell.CreateShortcut($t)
  $l.TargetPath = Join-Path $dst "runtime\pythonw.exe"
  $l.Arguments = '"' + (Join-Path $dst "ChurchTranslate Pro.pyw") + '"'
  $l.WorkingDirectory = Join-Path $dst "backend"
  $l.IconLocation = Join-Path $dst "app.ico"
  $l.Description = "ChurchTranslate Pro - live sermon interpretation"
  $l.Save()
}
# AI models: the "AI models" folder next to this installer (owner 2026-11-14: the installer installs them)
$models = @((Join-Path $PSScriptRoot "AI models"), (Join-Path $PSScriptRoot "..\AI models")) |
  Where-Object { Test-Path (Join-Path $_ "MODELS.txt") } | Select-Object -First 1
if ($models) {
  $md = Join-Path $env:APPDATA "ChurchTranslate Pro\models"
  Write-Host "Installing the AI models (large; this takes a while) ..."
  robocopy $models $md /E /XF "._*" "MODELS.txt" /NFL /NDL /NJH /NJS | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "Copying the AI models failed (robocopy $LASTEXITCODE)" }
} else {
  Write-Host "No 'AI models' folder next to the installer: download the models in the app's Models page."
}
Write-Host ""
Write-Host "Done. Start ChurchTranslate Pro from the desktop or the Start menu."
Write-Host "Windows may ask to allow network access for Python: allow Private networks (phones on the church Wi-Fi)."
