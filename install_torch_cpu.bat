@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

echo Installing PyTorch CPU packages...
".tools\python310\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
".tools\python310\python.exe" -m pip install -r requirements-training.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

if errorlevel 1 (
  echo.
  echo Tsinghua mirror failed. Trying official PyTorch CPU wheel index...
  ".tools\python310\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

echo.
echo PyTorch install command finished.
pause
