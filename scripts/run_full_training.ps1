[CmdletBinding()]
param(
    [ValidateSet("Prepare", "Train", "All", "Resume")]
    [string]$Mode = "Train",
    [string]$DatasetRoot = "C:\Users\charl\Downloads\Diabetes",
    [string]$CandidateDirectory = "",
    [string]$PreparedDirectory = "",
    [string]$RunDirectory = "",
    [int]$Epochs = 20,
    [int]$Patience = 6,
    [int]$BatchSize = 8,
    [int]$ImageSize = 224,
    [int]$Workers = 0,
    [int]$CpuThreads = 0,
    [double]$MaxHours = 30,
    [double]$UncertainWeightCap = 0.20,
    [int]$Seed = 42,
    [ValidateSet("mean_source_accuracy", "mean_source_qwk")]
    [string]$Selection = "mean_source_accuracy",
    [switch]$NoAmp
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot
$PythonPath = (Resolve-Path -LiteralPath (Join-Path $ProjectRoot ".venv-gpu\Scripts\python.exe")).Path
$DatasetRoot = (Resolve-Path -LiteralPath $DatasetRoot).Path
if ([string]::IsNullOrWhiteSpace($CandidateDirectory)) {
    $CandidateDirectory = Join-Path $DatasetRoot "prepared_all_candidates"
}
if ([string]::IsNullOrWhiteSpace($PreparedDirectory)) {
    $PreparedDirectory = Join-Path $DatasetRoot "prepared_full_training_v2"
}
$CandidateDirectory = [IO.Path]::GetFullPath($CandidateDirectory)
$PreparedDirectory = [IO.Path]::GetFullPath($PreparedDirectory)
$Candidates = Join-Path $CandidateDirectory "all_labeled_candidates.csv"
$CandidateSummary = Join-Path $CandidateDirectory "preparation_summary.json"
$Manifest = Join-Path $PreparedDirectory "full_training_manifest.csv"
$SummaryPath = Join-Path $PreparedDirectory "full_manifest_summary.json"

$Running = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match '(train_full_retina|train_combined_multiclass|prepare_all_retina_candidates|build_full_training_manifest|benchmark_full_batches|benchmark_full_pipeline)\.py' })
if ($Running.Count -gt 0) {
    throw "A retina preparation or training process is already running. Wait for it to finish before starting another."
}

function Invoke-RetinaPython {
    param([string[]]$Arguments, [string]$LogPath = "")
    $PriorPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($LogPath) {
            & $PythonPath @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
        } else {
            & $PythonPath @Arguments
        }
        $Code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PriorPreference
    }
    if ($Code -ne 0) { throw "Python exited with code $Code. Preserve the output folder and inspect the error." }
}

if ($Mode -in @("Prepare", "All")) {
    if (-not (Test-Path -LiteralPath $CandidateSummary)) {
        Write-Host "Inventorying and hashing labeled candidates. This can take a while."
        Invoke-RetinaPython -Arguments @("-u", (Join-Path $ProjectRoot "prepare_all_retina_candidates.py"), "--root", $DatasetRoot, "--output", $CandidateDirectory, "--seed", "$Seed")
    }
    if (-not (Test-Path -LiteralPath $Candidates)) { throw "Candidate inventory is incomplete: $CandidateDirectory" }
    if (-not (Test-Path -LiteralPath $SummaryPath)) {
        Write-Host "Grouping image families, checking labels and preserving the previous holdout. Fingerprints are cached for recovery."
        $Baseline = Join-Path $DatasetRoot "prepared_for_training\combined_five_grade_manifest.csv"
        Invoke-RetinaPython -Arguments @("-u", (Join-Path $ProjectRoot "scripts\build_full_training_manifest.py"), "--candidates", $Candidates, "--baseline-manifest", $Baseline, "--dataset-root", $DatasetRoot, "--output", $PreparedDirectory, "--seed", "$Seed")
    }
    if ($Mode -eq "Prepare") {
        Write-Host "Preparation finished. Review $SummaryPath"
        return
    }
}

if (-not (Test-Path -LiteralPath $Manifest) -or -not (Test-Path -LiteralPath $SummaryPath)) {
    throw "Full manifest is missing. Run with -Mode Prepare first."
}
$Summary = Get-Content -LiteralPath $SummaryPath -Raw | ConvertFrom-Json
Write-Host "Full manifest splits $($Summary.split_counts | ConvertTo-Json -Compress)"
Write-Host "Review $SummaryPath for exclusions and source counts."
Invoke-RetinaPython -Arguments @("-c", "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))")

if ($Mode -eq "Resume") {
    if ([string]::IsNullOrWhiteSpace($RunDirectory)) { throw "Supply -RunDirectory for Resume." }
    $RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
    if (-not (Test-Path -LiteralPath (Join-Path $RunDirectory "last.pt"))) { throw "last.pt is missing from $RunDirectory" }
} else {
    if ([string]::IsNullOrWhiteSpace($RunDirectory)) {
        $Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $RunDirectory = Join-Path $ProjectRoot "artifacts\runs\full-retina-seed$Seed-$Stamp"
    }
    $RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
    if ((Test-Path -LiteralPath $RunDirectory) -and @(Get-ChildItem -LiteralPath $RunDirectory -Force).Count -gt 0) {
        throw "Run directory is not empty. Choose a new path or use -Mode Resume."
    }
    New-Item -ItemType Directory -Path $RunDirectory -Force | Out-Null
}

$HoursText = $MaxHours.ToString([Globalization.CultureInfo]::InvariantCulture)
$CapText = $UncertainWeightCap.ToString([Globalization.CultureInfo]::InvariantCulture)
$TrainArgs = @("-u", (Join-Path $ProjectRoot "train_full_retina.py"), "--manifest", $Manifest,
    "--output", $RunDirectory, "--epochs", "$Epochs", "--patience", "$Patience", "--batch-size", "$BatchSize",
    "--image-size", "$ImageSize", "--workers", "$Workers", "--max-hours", $HoursText, "--seed", "$Seed", "--selection", $Selection,
    "--uncertain-weight-cap", $CapText)
if ($Mode -eq "Resume") { $TrainArgs += "--resume" }
if ($NoAmp) { $TrainArgs += "--no-amp" }
if ($CpuThreads -gt 0) { $TrainArgs += @("--cpu-threads", "$CpuThreads") }
Write-Host "Run directory $RunDirectory"
Write-Host "The time budget is checked after each epoch. Final evaluation takes additional time."
Invoke-RetinaPython -Arguments $TrainArgs -LogPath (Join-Path $RunDirectory "console.log")
Write-Host "Review best.pt, training_history.csv, validation_metrics.json and test_metrics.json in $RunDirectory"
