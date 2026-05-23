$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

New-Item -ItemType Directory -Force -Path ".tools", "downloads" | Out-Null

$pythonDir = Join-Path $root ".tools\python310"
$pythonExe = Join-Path $pythonDir "python.exe"
$zipPath = Join-Path $root "downloads\python-3.10.11-embed-amd64.zip"
$getPip = Join-Path $root "downloads\get-pip.py"

if (!(Test-Path $pythonExe)) {
  Write-Host "Downloading embedded Python 3.10 from Huawei Cloud mirror..."
  $ProgressPreference = "SilentlyContinue"
  Invoke-WebRequest `
    -Uri "https://mirrors.huaweicloud.com/python/3.10.11/python-3.10.11-embed-amd64.zip" `
    -OutFile $zipPath `
    -UseBasicParsing

  New-Item -ItemType Directory -Force -Path $pythonDir | Out-Null
  Expand-Archive -Path $zipPath -DestinationPath $pythonDir -Force
  $pth = Join-Path $pythonDir "python310._pth"
  (Get-Content $pth) -replace "#import site", "import site" | Set-Content $pth -Encoding ASCII
}

if (!(Test-Path (Join-Path $pythonDir "Lib\site-packages\pip"))) {
  Write-Host "Installing pip..."
  $ProgressPreference = "SilentlyContinue"
  Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing
  & $pythonExe $getPip --no-warn-script-location
}

Write-Host "Installing project dependencies from Tsinghua PyPI mirror..."
& $pythonExe -m pip install `
  -i "https://pypi.tuna.tsinghua.edu.cn/simple" `
  --trusted-host "pypi.tuna.tsinghua.edu.cn" `
  -r "requirements.txt"

$solutionBase = Join-Path $pythonDir "Lib\site-packages\mediapipe\python\solution_base.py"
if (Test-Path $solutionBase) {
  $content = Get-Content $solutionBase -Raw
  $old = "root_path = os.sep.join(os.path.abspath(__file__).split(os.sep)[:-3])"
  $new = "root_path = os.environ.get('MEDIAPIPE_RESOURCE_ROOT', os.sep.join(os.path.abspath(__file__).split(os.sep)[:-3]))"
  if ($content.Contains($old)) {
    $content.Replace($old, $new) | Set-Content $solutionBase -Encoding UTF8
  }
}

Write-Host "Setup complete."
