param([double]$SessionHours = 6)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Root ".venv-gpu\Scripts\python.exe"
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
$Prepared = Join-Path $Base "ssl-prepared-4"
$Output = Join-Path $Base "efficientnet-b0-d"
$Runner = Join-Path $PSScriptRoot "train_retina_d.py"
foreach ($Required in @($Python, $Runner, "$Prepared\data\dataset_index.json", "$Prepared\cache\prepared.json")) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required file: $Required" }
}
$Running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains("train_retina_d.py") -and $_.CommandLine.Contains($Output) }
if ($Running) { throw "Experiment D is already running." }
& $Python -u $Runner --data "$Prepared\data" --cache "$Prepared\cache" --output $Output `
    --size 384 --batch 4 --workers 2 --epochs 20 --patience 5 --session-hours $SessionHours
if ($LASTEXITCODE -ne 0) { throw "D exited with code $LASTEXITCODE. Preserve the checkpoint folder." }
