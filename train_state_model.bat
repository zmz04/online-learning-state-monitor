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
  --data-dir datasets\Learning_State_5Class ^
  --output models\learning_state_model.pt ^
  --report reports\learning_state_training_report.json ^
  --model mobilenet_v3_small ^
  --epochs 10 ^
  --batch-size 32 ^
  %*
pause
