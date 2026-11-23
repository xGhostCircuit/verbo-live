@echo off
rem Removes the app and its shortcuts. Settings, sessions and models stay in %APPDATA%\ChurchTranslate Pro.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Process | Where-Object { $_.Path -like \"$env:LOCALAPPDATA\Programs\ChurchTranslate Pro\*\" } | Stop-Process -Force; Remove-Item -Recurse -Force \"$env:LOCALAPPDATA\Programs\ChurchTranslate Pro\" -ErrorAction SilentlyContinue; Remove-Item \"$([Environment]::GetFolderPath('Programs'))\ChurchTranslate Pro.lnk\",\"$([Environment]::GetFolderPath('Desktop'))\ChurchTranslate Pro.lnk\" -ErrorAction SilentlyContinue"
echo ChurchTranslate Pro was removed. Your settings and models are still in %APPDATA%\ChurchTranslate Pro.
pause
