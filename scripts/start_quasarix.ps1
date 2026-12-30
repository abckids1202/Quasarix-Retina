$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
if (!(Test-Path $Python)) { throw 'The .venv-gpu Python environment is missing. See docs/QUASARIX_RUNBOOK.md.' }
if (!(Test-Path 'workstation\dist\index.html')) { throw 'Build the UI from the workstation directory with npm ci and npm run build.' }
& $Python -m uvicorn quasarix.server:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE

