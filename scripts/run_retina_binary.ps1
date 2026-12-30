param(
    [ValidateSet('Prepare','Check','D5','D6','Evaluate')][string]$Stage = 'Check',
    [ValidateRange(2,8)][int]$Batch = 4,
    [ValidateRange(1,16)][int]$Accumulate = 4,
    [ValidateRange(0,4)][int]$Workers = 1,
    [ValidateRange(2,10)][int]$Epochs = 6,
    [ValidateRange(1,9)][int]$HeadEpochs = 1,
    [ValidateRange(1,8)][int]$Patience = 3,
    [double]$SessionHours = 6,
    [string]$Checkpoint = ''
)
$ErrorActionPreference = 'Stop'
if ($HeadEpochs -ge $Epochs) { throw 'HeadEpochs must be smaller than Epochs.' }
if ($SessionHours -le 0 -or $SessionHours -gt 10) { throw 'SessionHours must be >0 and <=10.' }
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Data = Join-Path $Base 'd1-data'
$Init = Join-Path $Base 'efficientnet-d2-low-lr\best_qwk.pt'
$Manifests = Join-Path $Base 'binary-v2-manifests'
$D5 = Join-Path $Base 'binary-d5-b0-v1'
$D6 = Join-Path $Base "binary-d6-b1-e$Epochs-h$HeadEpochs-m$Batch-a$Accumulate-p$Patience-seed42"
$Runner = Join-Path $PSScriptRoot 'retina_binary.py'
foreach ($File in @($Python, $Runner, $Init, "$Data\data\phase6_manifest.csv", "$Data\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) { throw "Missing required file: $File" }
}
if ((Get-FileHash -LiteralPath $Init -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f') {
    throw 'D2 checkpoint checksum mismatch.'
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'retina_binary\.py|train_retina_|train_full_retina\.py' }
if ($Running) { throw 'A retina training or binary process is already running. Wait for it to stop.' }
$Output = if ($Stage -eq 'D5') { $D5 } elseif ($Stage -eq 'D6') { $D6 } else { Join-Path $Base 'binary-check-unused' }
if ($Stage -eq 'D6') {
    $Baseline = Join-Path $D5 'metrics.json'
    if (-not (Test-Path -LiteralPath $Baseline)) { throw 'Run -Stage D5 first to establish the binary baseline.' }
    $Metrics = Get-Content -LiteralPath $Baseline -Raw | ConvertFrom-Json
    if ($Metrics.manifest_sha256 -ne (Get-Content -LiteralPath "$Manifests\manifest_record.json" -Raw | ConvertFrom-Json).train_val_sha256) {
        throw 'D5 and D6 manifests differ.'
    }
}
if ($Stage -eq 'Evaluate') {
    if (-not $Checkpoint) { $Checkpoint = Join-Path $D6 'best_auc.pt' }
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint missing: $Checkpoint" }
    $Output = Join-Path $Base ("binary-dev-eval-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
}
$Mode = $Stage.ToLowerInvariant()
$Arguments = @('-u', $Runner, $Mode, '--data', "$Data\data", '--cache', "$Data\cache",
    '--manifests', $Manifests, '--init', $Init, '--output', $Output,
    '--batch', "$Batch", '--accumulate', "$Accumulate", '--workers', "$Workers", '--size', '384',
    '--epochs', "$Epochs", '--head-epochs', "$HeadEpochs", '--patience', "$Patience", '--session-hours', "$SessionHours")
if ($Stage -eq 'Evaluate') { $Arguments += @('--checkpoint', $Checkpoint) }
& $Python @Arguments
if ($LASTEXITCODE -eq 3) { throw 'Session paused. Run the identical D6 command to resume.' }
if ($LASTEXITCODE -ne 0) { throw "Binary $Stage exited with code $LASTEXITCODE. Preserve existing artifacts." }
if ($Stage -in @('D5','Evaluate')) {
    & $Python (Join-Path $PSScriptRoot 'summarize_retina_binary.py') --manifests $Manifests `
        --predictions (Join-Path $Output 'predictions.csv') --output (Join-Path $Output 'calibration-uncertainty.json')
    if ($LASTEXITCODE -ne 0) { throw 'Metrics saved, but calibration summary failed. Preserve the output.' }
}
Write-Host "Binary $Stage finished. Output: $Output"
