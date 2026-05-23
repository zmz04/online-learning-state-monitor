@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

".tools\python310\python.exe" -m pip install pandas scipy librosa soundfile -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
".tools\python310\python.exe" training\build_minimal_1200_dataset.py
pause
