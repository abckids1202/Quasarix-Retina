param([double]$SessionHours = 6)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root ".venv-gpu\Scripts\python.exe"
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
$Data = Join-Path $Base "d1-data"
$Init = Join-Path $Data "init_d_qwk.pt"
$Output = Join-Path $Base "efficientnet-d1"
$Runner = Join-Path $PSScriptRoot "train_retina_d1.py"
foreach ($Required in @($Python, $Init, $Runner, "$Data\intake_report.json", "$Data\data\dataset_index.json", "$Data\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_(d1|d|ssl_finetune)\.py' }
if ($Running) { throw "Another local retina training process is running." }
& $Python -u $Runner --data "$Data\data" --cache "$Data\cache" --output $Output --init-checkpoint $Init `
    --size 384 --batch 4 --workers 2 --epochs 20 --patience 5 --session-hours $SessionHours
if ($LASTEXITCODE -ne 0) { throw "D1 exited with code $LASTEXITCODE. Preserve the output folder." }
