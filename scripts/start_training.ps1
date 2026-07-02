param(
  [int]$Epochs = 120,
  [int]$ImgSize = 640,
  [string]$Model = "yolo11n.pt",
  [string]$Data = "datasets/merged-riichi-37/data.yaml",
  [string]$Project = "runs/mahjong",
  [string]$Name = "riichi-37-yolo11n-640",
  [string]$Device = "0",
  [string]$Batch = "-1",
  [int]$Workers = 0,
  [int]$Patience = 30
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$Yolo = Join-Path $Root ".venv\Scripts\yolo.exe"
if (-not (Test-Path $Yolo)) {
  throw "Expected yolo.exe at $Yolo. Run scripts\bootstrap_training.ps1 first."
}
if (-not (Test-Path (Join-Path $Root $Data))) {
  throw "Dataset config is missing: $Data"
}

$ProjectPath = $Project
if (-not [System.IO.Path]::IsPathRooted($ProjectPath)) {
  $ProjectPath = Join-Path $Root $ProjectPath
}
$ProjectPath = (New-Item -ItemType Directory -Force -Path $ProjectPath).FullName

$LogDir = Join-Path $Root "runs\mahjong\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$OutLog = Join-Path $LogDir "$Name-$Stamp.out.log"
$ErrLog = Join-Path $LogDir "$Name-$Stamp.err.log"
$PidFile = Join-Path $LogDir "$Name-$Stamp.pid"

$ArgsList = @(
  "detect",
  "train",
  "model=$Model",
  "data=$Data",
  "epochs=$Epochs",
  "imgsz=$ImgSize",
  "batch=$Batch",
  "device=$Device",
  "workers=$Workers",
  "project=$ProjectPath",
  "name=$Name",
  "patience=$Patience",
  "close_mosaic=10",
  "degrees=6",
  "translate=0.08",
  "scale=0.4",
  "fliplr=0.0"
)

$Process = Start-Process `
  -FilePath $Yolo `
  -ArgumentList $ArgsList `
  -WorkingDirectory $Root `
  -WindowStyle Hidden `
  -RedirectStandardOutput $OutLog `
  -RedirectStandardError $ErrLog `
  -PassThru

$Process.Id | Set-Content -Path $PidFile -Encoding ascii

Write-Host "started_pid=$($Process.Id)"
Write-Host "stdout_log=$OutLog"
Write-Host "stderr_log=$ErrLog"
Write-Host "pid_file=$PidFile"
