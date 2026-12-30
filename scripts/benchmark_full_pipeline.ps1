[CmdletBinding()]
param(
    [string]$Manifest = "C:\Users\charl\Downloads\Diabetes\prepared_full_training_v2\full_training_manifest.csv",
    [int]$TimedImages = 512
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonPath = (Resolve-Path -LiteralPath (Join-Path $ProjectRoot ".venv-gpu\Scripts\python.exe")).Path
$Running = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match '(train_full_retina|train_combined_multiclass|prepare_all_retina_candidates|build_full_training_manifest|benchmark_full_batches|benchmark_full_pipeline)\.py' })
if ($Running.Count -gt 0) {
    throw "Training or benchmarking is already running. Stop it before benchmarking."
}
& $PythonPath -u (Join-Path $ProjectRoot "scripts\benchmark_full_pipeline.py") --manifest $Manifest --timed-images $TimedImages
if ($LASTEXITCODE -ne 0) { throw "Pipeline benchmark failed with exit code $LASTEXITCODE." }
