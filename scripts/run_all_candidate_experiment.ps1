[CmdletBinding()]
param(
    [ValidateSet("Prepare", "Train", "All", "Resume")]
    [string]$Mode = "Prepare",
    [string]$DatasetRoot = "C:\Users\charl\Downloads\Diabetes",
    [string]$PreparedDirectory = "",
    [string]$PythonPath = "",
    [string]$RunDirectory = "",
    [int]$Epochs = 15,
    [int]$Patience = 4,
    [int]$BatchSize = 4,
    [int]$ImageSize = 224,
    [int]$Workers = 0,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

if ([string]::IsNullOrWhiteSpace($PythonPath)) {
    $VenvPython = Join-Path $ProjectRoot ".venv-gpu\Scripts\python.exe"
    if (Test-Path -LiteralPath $VenvPython) {
        $PythonPath = (Resolve-Path -LiteralPath $VenvPython).Path
    } else {
        $PythonCommand = Get-Command python -ErrorAction Stop
        $PythonPath = $PythonCommand.Source
    }
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python executable not found: $PythonPath"
}

$DatasetRoot = (Resolve-Path -LiteralPath $DatasetRoot).Path
if ([string]::IsNullOrWhiteSpace($PreparedDirectory)) {
    $PreparedDirectory = Join-Path $DatasetRoot "prepared_all_candidates"
} else {
    $PreparedDirectory = [IO.Path]::GetFullPath($PreparedDirectory)
}
$Manifest = Join-Path $PreparedDirectory "training_manifest.csv"
$SummaryPath = Join-Path $PreparedDirectory "preparation_summary.json"
$PrepareScript = Join-Path $ProjectRoot "prepare_all_retina_candidates.py"
$TrainerScript = Join-Path $ProjectRoot "train_combined_multiclass.py"

$RunningTrainers = @(
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_combined_multiclass\.py" }
)
if ($RunningTrainers.Count -gt 0) {
    $Pids = ($RunningTrainers | ForEach-Object { $_.ProcessId }) -join ", "
    throw "A retina training process is already running (PID $Pids). Let it finish before preparing or starting another run."
}

if ($Mode -in @("Prepare", "All")) {
    if (-not (Test-Path -LiteralPath $Manifest)) {
        Write-Host "Building the all-candidate manifest. This reads and verifies about 340,000 labeled image candidates; source images are not moved or deleted."
        $PriorErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $PythonPath -u $PrepareScript --root $DatasetRoot --output $PreparedDirectory --seed $Seed
        $PrepareExitCode = $LASTEXITCODE
        $ErrorActionPreference = $PriorErrorActionPreference
        if ($PrepareExitCode -ne 0) {
            throw "Dataset preparation failed with exit code $PrepareExitCode. Preserve the output folder and inspect the error before retrying."
        }
    } else {
        Write-Host "Using the existing all-candidate manifest: $Manifest"
    }
    if ($Mode -eq "Prepare") {
        if (-not (Test-Path -LiteralPath $Manifest) -or -not (Test-Path -LiteralPath $SummaryPath)) {
            throw "Preparation did not produce both training_manifest.csv and preparation_summary.json. Preserve the output folder and inspect the errors."
        }
        Write-Host "Preparation complete. Review $SummaryPath before starting training."
        return
    }
}

if (-not (Test-Path -LiteralPath $Manifest) -or -not (Test-Path -LiteralPath $SummaryPath)) {
    throw "The all-candidate manifest or its preparation summary is missing. Run with -Mode Prepare first."
}
$Summary = Get-Content -LiteralPath $SummaryPath -Raw | ConvertFrom-Json
$TrainingRows = [int]$Summary.training_manifest_rows
$TrainRows = [int]$Summary.training_split_counts.train
if ($TrainingRows -lt 250000 -or $TrainRows -lt 175000) {
    throw "The prepared manifest has only $TrainingRows eligible rows ($TrainRows train). Expected the expanded 300k-candidate pool; stop and inspect $SummaryPath."
}
Write-Host "Manifest rows=$TrainingRows; training rows=$TrainRows; split counts=$($Summary.training_split_counts | ConvertTo-Json -Compress)"
Write-Host "Label status counts=$($Summary.label_status_counts | ConvertTo-Json -Compress)"

$PriorErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$GpuCheck = & $PythonPath -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert torch.cuda.is_available(), 'CUDA is required for this long run.'"
$GpuExitCode = $LASTEXITCODE
$ErrorActionPreference = $PriorErrorActionPreference
if ($GpuExitCode -ne 0) {
    throw "CUDA check failed. Install/activate the CUDA-enabled venv and verify torch.cuda.is_available() before training."
}
$GpuCheck

if ($Mode -eq "Resume") {
    if ([string]::IsNullOrWhiteSpace($RunDirectory)) {
        throw "Resume requires -RunDirectory pointing to the existing all-candidate run folder."
    }
    $RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
    if (-not (Test-Path -LiteralPath (Join-Path $RunDirectory "last.pt"))) {
        throw "Cannot resume; last.pt is missing from $RunDirectory"
    }
} else {
    if ([string]::IsNullOrWhiteSpace($RunDirectory)) {
        $Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $RunDirectory = Join-Path $ProjectRoot "artifacts\runs\all-candidates-fivegrade-seed$Seed-$Stamp"
    }
    $RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
    if ((Test-Path -LiteralPath $RunDirectory) -and (Get-ChildItem -LiteralPath $RunDirectory -Force | Measure-Object).Count -gt 0) {
        throw "Run directory is not empty: $RunDirectory. Choose another directory or use -Mode Resume with its existing checkpoint."
    }
    New-Item -ItemType Directory -Path $RunDirectory -Force | Out-Null
}

$Log = Join-Path $RunDirectory "console.log"
$TrainerArgs = @(
    "-u", $TrainerScript,
    "--manifest", $Manifest,
    "--output", $RunDirectory,
    "--epochs", "$Epochs",
    "--patience", "$Patience",
    "--batch-size", "$BatchSize",
    "--image-size", "$ImageSize",
    "--workers", "$Workers",
    "--seed", "$Seed",
    "--require-cuda"
)
if ($Mode -eq "Resume") {
    $TrainerArgs += "--resume"
}

Write-Host "Starting five-grade training. Run folder: $RunDirectory"
Write-Host "A 300k+ manifest means roughly 4.8x as many train batches per epoch as the 50,184-row run, so expect a much longer run."
$PriorErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $PythonPath @TrainerArgs 2>&1 | Tee-Object -FilePath $Log -Append
$TrainExitCode = $LASTEXITCODE
$ErrorActionPreference = $PriorErrorActionPreference
if ($TrainExitCode -ne 0) {
    throw "Training exited with code $TrainExitCode. Keep the run folder and inspect $Log; resume with -Mode Resume -RunDirectory `"$RunDirectory`"."
}
Write-Host "Training complete. Review best.pt, validation_metrics.json, test_metrics.json, and $Log"
