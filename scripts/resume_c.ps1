$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root ".venv-gpu\Scripts\python.exe"
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
$Prepared = Join-Path $Base "ssl-prepared-4"
$Encoder = Join-Path $Base "ssl-trial-4\encoder.pt"
$Output = Join-Path $Base "ssl-finetune-trial-4"
$Runner = Join-Path $PSScriptRoot "train_retina_ssl_finetune.py"

foreach ($Required in @($Python, $Encoder, "$Prepared\data\dataset_index.json", "$Prepared\cache\prepared.json", "$Output\latest.pt", $Runner)) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains("train_retina_ssl_finetune.py") -and $_.CommandLine.Contains($Output) }
if ($Running) { throw "C is already running. Wait for it to stop before resuming." }

& $Python -u $Runner --data "$Prepared\data" --cache "$Prepared\cache" `
    --encoder-init $Encoder --output $Output --size 384 --batch 4 --workers 2 `
    --epochs 20 --patience 5 --session-hours 6
if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE. Keep the checkpoint folder." }
