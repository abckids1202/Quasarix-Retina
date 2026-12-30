param(
    [ValidateRange(1,2)][int]$Epochs = 1,
    [ValidateSet(1,2)][int]$MicroBatch = 2,
    [ValidateRange(0,4)][int]$Workers = 1,
    [double]$SessionHours = 6,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($SessionHours -le 0 -or $SessionHours -gt 10) { throw 'SessionHours must be between 0 and 10.' }
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Data = Join-Path $Base 'd4-fdr-data'
$Init = Join-Path $Base 'd2-init\best_qwk.pt'
$Runner = Join-Path $PSScriptRoot 'train_retina_d3.py'
foreach ($Required in @($Python, $Init, $Runner, "$Data\build_report.json", "$Data\data\dataset_index.json", "$Data\cache\prepared.json", "$Base\d2-init\snapshot.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Report = Get-Content -LiteralPath "$Data\build_report.json" -Raw | ConvertFrom-Json
if ($Report.status -ne 'ready_research_trial') { throw 'D4 data build is incomplete.' }
$Snapshot = Get-Content -LiteralPath "$Base\d2-init\snapshot.json" -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $Init -Algorithm SHA256).Hash -ne $Snapshot.sha256) { throw 'Frozen initialization checksum mismatch.' }
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_|train_full_retina\.py' }
if ($Running) { throw 'Another retina trainer is running. Wait for it to finish.' }
$Output = Join-Path $Base "d4-fdr-b-e$Epochs-m$MicroBatch-seed42"
$Arguments = @('-u', $Runner, '--trial', 'B', '--data', "$Data\data", '--cache', "$Data\cache",
    '--output', $Output, '--init-checkpoint', $Init, '--epochs', "$Epochs",
    '--batch', "$MicroBatch", '--accumulate', "$(4 / $MicroBatch)", '--workers', "$Workers",
    '--session-hours', "$SessionHours")
if ($CheckOnly) { $Arguments += '--check-only' }
& $Python @Arguments
if ($LASTEXITCODE -eq 3) { throw 'Session paused. Rerun the same command to resume.' }
if ($LASTEXITCODE -ne 0) { throw "D4 exited with code $LASTEXITCODE. Preserve the run folder." }
