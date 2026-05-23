@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:5000'"
".tools\python310\python.exe" server.py
pause
