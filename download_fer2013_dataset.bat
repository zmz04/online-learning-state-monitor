@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

".tools\python310\python.exe" training\download_fer2013_enhanced.py %*
pause
