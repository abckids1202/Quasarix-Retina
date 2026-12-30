$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root '.venv-gpu\Scripts\python.exe'
& $Python -m unittest discover -s tests -p 'test_quasarix*.py'
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed.' }
& $Python -m scripts.verify_quasarix
if ($LASTEXITCODE -ne 0) { throw 'Parity verification failed.' }
Push-Location (Join-Path $Root 'workstation')
try {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'UI build failed.' }
    npx playwright test
    if ($LASTEXITCODE -ne 0) { throw 'Browser tests failed.' }
} finally { Pop-Location }
