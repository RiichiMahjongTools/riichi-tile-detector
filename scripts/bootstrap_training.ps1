param(
  [string]$Python = "3.11",
  [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128",
  [string]$TorchVersion = "2.10.0+cu128",
  [string]$TorchvisionVersion = "0.25.0+cu128"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$Uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $Uv) {
  throw "uv was not found on PATH."
}

if (-not (Test-Path ".venv")) {
  & $Uv.Source venv --python $Python
}

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
  throw "Expected venv Python at $PythonExe"
}

& $Uv.Source pip install `
  --python $PythonExe `
  --index-url $TorchIndexUrl `
  --extra-index-url "https://pypi.org/simple" `
  --index-strategy unsafe-best-match `
  "torch==$TorchVersion" `
  "torchvision==$TorchvisionVersion"
& $Uv.Source pip install --python $PythonExe -e .
& $Uv.Source pip install --python $PythonExe "numpy>=1.26,<2.3" "opencv-python>=4.10,<5"

& $PythonExe scripts\check_training_env.py
