param(
    [ValidateRange(2,10)][int]$Epochs = 6,
    [ValidateRange(1,9)][int]$HeadEpochs = 1,
    [ValidateRange(2,8)][int]$Batch = 4,
    [ValidateRange(1,16)][int]$Accumulate = 4,
    [ValidateRange(0,4)][int]$Workers = 1,
    [ValidateRange(1,8)][int]$Patience = 3,
    [double]$SessionHours = 6,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($HeadEpochs -ge $Epochs -or $SessionHours -le 0 -or $SessionHours -gt 10) { throw 'Invalid stage or session settings.' }
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Init = Join-Path $Base 'efficientnet-d2-low-lr\best_qwk.pt'
$Manifests = Join-Path $Base 'binary-v2-manifests'
$Cache = Join-Path $Base 'd1-data\cache'
$Runner = Join-Path $PSScriptRoot 'train_retina_binary_d7.py'
foreach ($File in @($Python, $Init, $Runner, "$Manifests\manifest_record.json", "$Cache\prepared.json", "$Base\binary-d6-b1-e6-h1-m4-a4-p3-seed42\status.json")) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) { throw "Missing required file: $File" }
}
if ((Get-FileHash -LiteralPath $Init -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f') {
    throw 'D2 initialization checksum mismatch.'
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'retina_binary|train_retina_|train_full_retina\.py' }
if ($Running) { throw 'Another RetinaBench process is running.' }
$Output = Join-Path $Base "binary-d7-weighted-e$Epochs-h$HeadEpochs-m$Batch-a$Accumulate-p$Patience-seed42"
$Arguments = @('-u', $Runner, '--manifests', $Manifests, '--cache', $Cache, '--init', $Init, '--output', $Output,
    '--batch', "$Batch", '--accumulate', "$Accumulate", '--workers', "$Workers", '--epochs', "$Epochs",
    '--head-epochs', "$HeadEpochs", '--patience', "$Patience", '--session-hours', "$SessionHours")
if ($CheckOnly) { $Arguments += '--check-only' }
& $Python @Arguments
if ($LASTEXITCODE -eq 3) { throw 'Session paused. Rerun the identical command to resume D7.' }
if ($LASTEXITCODE -ne 0) { throw "D7 exited with code $LASTEXITCODE. Preserve its output folder." }
if (-not $CheckOnly) { Write-Host "D7 output: $Output" }
