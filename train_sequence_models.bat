@echo off
setlocal
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  echo Embedded Python was not found. Run install_dependencies.bat first.
  pause
  exit /b 1
)

".tools\python310\python.exe" training\train_sequence_models.py --epochs 8
pause
