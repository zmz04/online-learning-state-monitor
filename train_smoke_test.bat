@echo off
cd /d "%~dp0"

if not exist ".tools\python310\python.exe" (
  powershell -ExecutionPolicy Bypass -File "%~dp0setup_python.ps1"
)

".tools\python310\python.exe" -c "import torch, torchvision" 2>NUL
if errorlevel 1 (
  call "%~dp0install_torch_cpu.bat"
)

".tools\python310\python.exe" training\train_image_classifier.py ^
  --smoke-test ^
  --output models\smoke_image_classifier.pt ^
  --report reports\smoke_training_report.json ^
  --model tiny_cnn ^
  --epochs 20 ^
  --batch-size 16 ^
  --lr 0.01 ^
  --no-pretrained ^
  %*
pause
