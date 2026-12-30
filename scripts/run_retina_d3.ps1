param(
    [ValidateSet('Loss','Resolution','Backbone','Control','A','B','R384','R512','B0','ConvNeXt')]
    [string]$Trial = 'Loss',
    [ValidateRange(1,2)][int]$Epochs = 2,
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
$Runner = Join-Path $PSScriptRoot 'train_retina_d3.py'
foreach ($Required in @($Python, $Runner, $Init, (Join-Path $Base 'd2-init\snapshot.json'), "$Data\data\dataset_index.json", "$Data\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Snapshot = Get-Content -LiteralPath (Join-Path $Base 'd2-init\snapshot.json') -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $Init -Algorithm SHA256).Hash -ne $Snapshot.sha256) { throw 'Frozen D1 initialization checksum mismatch.' }
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_retina_(d1|d3|d|ssl_finetune)\.py|train_full_retina\.py' }
if ($Running) { throw 'Another retina trainer is running. Stop it or wait before starting D3.' }
$Stages = @{
    Loss = @('Control','A','B')
    Resolution = @('R384','R512')
    Backbone = @('B0','ConvNeXt')
}
$Canonical = @('Loss','Resolution','Backbone','Control','A','B','R384','R512','B0','ConvNeXt') | Where-Object { $_ -eq $Trial } | Select-Object -First 1
$Trials = if ($Stages.ContainsKey($Canonical)) { $Stages[$Canonical] } else { @($Canonical) }
$Accumulate = 4 / $MicroBatch
if ($CheckOnly) {
    & $Python -u $Runner --trial A --data "$Data\data" --cache "$Data\cache" `
        --output (Join-Path $Base 'd3-preflight') --init-checkpoint $Init --epochs $Epochs `
        --batch $MicroBatch --accumulate $Accumulate --workers $Workers --session-hours $SessionHours --check-only
    if ($LASTEXITCODE -ne 0) { throw 'D3 preflight failed.' }
    return
}
foreach ($Name in $Trials) {
    $Output = Join-Path $Base "d3-$Name-e$Epochs-m$MicroBatch-seed42"
    $RequiredFree = if ($Name -eq 'ConvNeXt') { 3GB } else { 1GB }
    $Drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($Base))
    if ($Drive.AvailableFreeSpace -lt $RequiredFree) { throw "Insufficient free space for $Name. Free disk space before retrying." }
    Write-Output "D3 $Name, $Epochs epoch(s), output $Output"
    & $Python -u $Runner --trial $Name --data "$Data\data" --cache "$Data\cache" --output $Output `
        --init-checkpoint $Init --epochs $Epochs --batch $MicroBatch --accumulate $Accumulate `
        --workers $Workers --session-hours $SessionHours
    if ($LASTEXITCODE -eq 3) { throw "D3 $Name paused at its session limit. Rerun the same command to resume." }
    if ($LASTEXITCODE -ne 0) { throw "D3 $Name exited with code $LASTEXITCODE. Preserve its output folder." }
}
Write-Output 'Selected D3 trials completed. Use review_retina_d3.ps1 to compare results.'
