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
$Data = Join-Path $Base 'd1-data'
$Init = Join-Path $Base 'd2-init\best_qwk.pt'
$Runner = Join-Path $PSScriptRoot 'train_retina_d6.py'
foreach ($Required in @($Python, $Runner, $Init, "$Base\d2-init\snapshot.json", "$Data\data\dataset_index.json", "$Data\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Snapshot = Get-Content -LiteralPath "$Base\d2-init\snapshot.json" -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $Init -Algorithm SHA256).Hash -ne $Snapshot.sha256) { throw 'Frozen initialization checksum mismatch.' }
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_|train_full_retina\.py' }
if ($Running) { throw 'Another retina trainer is running.' }
$Output = Join-Path $Base "d6-swce-e$Epochs-m$MicroBatch-seed42"
$Arguments = @('-u', $Runner, '--trial', 'SWCE', '--data', "$Data\data", '--cache', "$Data\cache",
    '--output', $Output, '--init-checkpoint', $Init, '--epochs', "$Epochs",
    '--batch', "$MicroBatch", '--accumulate', "$(4 / $MicroBatch)", '--workers', "$Workers",
    '--session-hours', "$SessionHours")
if ($CheckOnly) { $Arguments += '--check-only' }
& $Python @Arguments
if ($LASTEXITCODE -eq 3) { throw 'Session paused. Rerun the same command to resume.' }
if ($LASTEXITCODE -ne 0) { throw "D6 exited with code $LASTEXITCODE. Preserve the run folder." }
