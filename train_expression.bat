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
  --data-dir datasets\FER_2013 ^
  --output models\fer_expression_model.pt ^
  --report reports\fer_expression_training_report.json ^
  --model mobilenet_v3_small ^
  --epochs 8 ^
  --batch-size 64 ^
  %*
pause
