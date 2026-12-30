param([Parameter(Mandatory=$true)][ValidateSet('Status','Extract','Train')][string]$Stage)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = (Resolve-Path (Join-Path $Root '.venv-gpu\Scripts\python.exe')).Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Manifests = Join-Path $Base 'binary-v2-manifests'
$Plan = Join-Path $Base 'd10-plan-primary-v2'
$Cache = Join-Path $Base 'd1-data\cache'
$Checkpoint = Join-Path $Base 'binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt'
$Features = Join-Path $Base 'd10-b-features-primary-v2'
$Output = Join-Path $Base 'd10-b-pilot-primary-v2'
$Predictions = Join-Path $Base 'binary-dev-eval-20261225-223737-043\predictions.csv'
$Audit = Join-Path $Root 'artifacts\audits\binary-d10-20261226'
if ($Stage -eq 'Status') {
    foreach ($File in @("$Plan\plan.json", "$Features\progress.json", "$Features\complete.json", "$Output\report.json")) {
        if (Test-Path $File) {
            $Data = Get-Content -Raw $File | ConvertFrom-Json
            [pscustomobject]@{ File=$File; Cursor=$Data.cursor; Counts=$Data.counts; Decision=$Data.decision }
        }
    }
    return
}
$Mutex = [System.Threading.Mutex]::new($false, 'Local\RetinaBenchD10Pilot')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $Locked = $true }
    if (-not $Locked) { throw 'Another D10 launcher is running.' }
    if ($Stage -eq 'Extract') {
        $Verification = Get-Content -Raw "$Audit\cache-primary-verification.json" | ConvertFrom-Json
        $Bench = Get-Content -Raw "$Audit\benchmark-primary.json" | ConvertFrom-Json
        $Info = Get-Content -Raw "$Plan\plan.json" | ConvertFrom-Json
        if ($Info.source_policy -ne 'direct_source_candidates' -or $Verification.status -ne 'passed' -or $Verification.cohort_sha256 -ne $Info.cohort_sha256 -or $Bench.cohort_sha256 -ne $Info.cohort_sha256) {
            throw 'Cache verification or benchmark does not match the plan.'
        }
        & $Py -u "$Root\scripts\run_retina_d10.py" extract --manifests $Manifests --plan $Plan --cache $Cache --checkpoint $Checkpoint --output $Features
    } else {
        if (-not (Test-Path "$Features\complete.json")) { throw 'Complete feature extraction first.' }
        & $Py -u "$Root\scripts\run_retina_d10.py" train --manifests $Manifests --plan $Plan --features $Features --predictions $Predictions --output $Output
    }
    if ($LASTEXITCODE -ne 0) { throw "D10 $Stage stopped. Preserve all outputs and inspect the error." }
} finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
