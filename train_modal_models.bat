@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

".tools\python310\python.exe" -m pip install scikit-learn pandas joblib librosa soundfile -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
".tools\python310\python.exe" training\train_modal_models.py
pause
