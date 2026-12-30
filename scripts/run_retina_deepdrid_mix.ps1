param([double]$SessionHours = 6)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root ".venv-gpu\Scripts\python.exe"
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
$Mix = Join-Path $Base "deepdrid-mix-1"
$Output = Join-Path $Base "efficientnet-deepdrid-mix-1"
$Runner = Join-Path $PSScriptRoot "train_retina_d.py"
foreach ($Required in @($Python, $Runner, "$Mix\intake_report.json", "$Mix\data\dataset_index.json", "$Mix\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_(d|ssl_finetune)\.py' }
if ($Running) { throw "Another local retina training process is running. Stop it safely before starting this one." }
& $Python -u $Runner --data "$Mix\data" --cache "$Mix\cache" --output $Output `
    --size 384 --batch 4 --workers 2 --epochs 20 --patience 5 --session-hours $SessionHours
if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE. Keep the checkpoint folder." }
