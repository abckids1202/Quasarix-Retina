param([double]$SessionHours = 6)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Data = Join-Path $Base 'd1-data'
$D1 = Join-Path $Base 'efficientnet-d1\best_qwk.pt'
$Snapshot = Join-Path $Base 'd2-init'
$Output = Join-Path $Base 'efficientnet-d2-low-lr'
foreach ($Required in @($Python, $D1, "$Data\data\dataset_index.json", "$Data\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_d1\.py' -and $_.CommandLine.Contains('efficientnet-d2-low-lr') }
if ($Running) { throw 'D2 is already running.' }
& $Python (Join-Path $PSScriptRoot 'snapshot_retina_d2.py') --source $D1 --destination $Snapshot
if ($LASTEXITCODE -ne 0) { throw 'Could not freeze D1 checkpoint.' }
& $Python -u (Join-Path $PSScriptRoot 'train_retina_d1.py') --data "$Data\data" --cache "$Data\cache" `
    --output $Output --init-checkpoint "$Snapshot\best_qwk.pt" --size 384 --batch 4 --workers 1 `
    --epochs 1 --patience 1 --lr 0.0001 --session-hours $SessionHours
if ($LASTEXITCODE -ne 0) { throw "D2 exited with code $LASTEXITCODE. Preserve the output folder." }
