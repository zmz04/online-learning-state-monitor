@echo off
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0package_release.ps1" -Mode Full
pause
