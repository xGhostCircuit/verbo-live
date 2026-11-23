@echo off
rem Double-click to run the ChurchTranslate Windows test kit (see test-kit.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0test-kit.ps1" %*
echo.
pause
