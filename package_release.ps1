param(
  [ValidateSet("Full", "Lite")]
  [string]$Mode = "Full"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$releaseRoot = Join-Path $root "release"
$packageName = if ($Mode -eq "Full") { "study-monitor-full" } else { "study-monitor-lite" }
$stage = Join-Path $releaseRoot $packageName
$zip = Join-Path $releaseRoot "$packageName.zip"

if (Test-Path $stage) {
  Remove-Item -Recurse -Force $stage
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$files = @(
  "server.py",
  "vision_detector.py",
  "trained_expression.py",
  "sequence_models.py",
  "runtime_models.py",
  "multimodal_fusion.py",
  "camera_probe.py",
  "dataset_adapters.py",
  "index.html",
  "styles.css",
  "app.js",
  "README.md",
  "DATASETS.md",
  "PROJECT_EXPLANATION.md",
  "COMPLETION_STATUS.md",
  "MINIMAL_1200_WORKFLOW.md",
  "requirements.txt",
  "requirements-training.txt",
  "setup_python.ps1",
  "run.bat",
  "install_torch_cpu.bat",
  "download_fer2013_dataset.bat",
  "build_minimal_1200_dataset.bat",
  "train_smoke_test.bat",
  "train_state_model.bat",
  "train_expression.bat",
  "train_sequence_models.bat",
  "train_modal_models.bat",
  "prepare_datasets.bat",
  "prepare_public_datasets.bat",
  "test_camera.bat",
  "stop_server.bat"
)

foreach ($file in $files) {
  Copy-Item -Path (Join-Path $root $file) -Destination $stage -Force
}

if ($Mode -eq "Full") {
  Copy-Item -Path (Join-Path $root ".tools") -Destination (Join-Path $stage ".tools") -Recurse -Force
}

Copy-Item -Path (Join-Path $root "training") -Destination (Join-Path $stage "training") -Recurse -Force
if (Test-Path (Join-Path $root "tools")) {
  Copy-Item -Path (Join-Path $root "tools") -Destination (Join-Path $stage "tools") -Recurse -Force
}
if (Test-Path (Join-Path $root "datasets\annotation_guide.md")) {
  New-Item -ItemType Directory -Force -Path (Join-Path $stage "datasets") | Out-Null
  Copy-Item -Path (Join-Path $root "datasets\annotation_guide.md") -Destination (Join-Path $stage "datasets") -Force
}
if (Test-Path (Join-Path $root "TRAINING.md")) {
  Copy-Item -Path (Join-Path $root "TRAINING.md") -Destination $stage -Force
}

$modelsRoot = Join-Path $root "models"
if (Test-Path $modelsRoot) {
  $modelFiles = Get-ChildItem -Path $modelsRoot -Filter "*.pt" -File -ErrorAction SilentlyContinue
  if ($modelFiles.Count -gt 0) {
    $modelStage = Join-Path $stage "models"
    New-Item -ItemType Directory -Force -Path $modelStage | Out-Null
    foreach ($modelFile in $modelFiles) {
      Copy-Item -Path $modelFile.FullName -Destination $modelStage -Force
    }
  }
}

if (Test-Path $zip) {
  Remove-Item -Force $zip
}

Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -Force

Write-Host "Package created: $zip"
if ($Mode -eq "Full") {
  Write-Host "Full mode includes .tools, so recipients usually do not need to install Python."
} else {
  Write-Host "Lite mode excludes .tools. Recipients need internet access for setup_python.ps1."
}
