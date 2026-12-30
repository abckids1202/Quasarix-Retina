$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$OldWidth = $env:QUASARIX_QA_WIDTH
$OldHeight = $env:QUASARIX_QA_HEIGHT
Push-Location (Join-Path $Root 'workstation')
try {
    foreach ($Size in @(@(1440, 900), @(1920, 1080))) {
        $env:QUASARIX_QA_WIDTH = [string]$Size[0]
        $env:QUASARIX_QA_HEIGHT = [string]$Size[1]
        Write-Output "Testing $($Size[0]) x $($Size[1])"
        & node .\node_modules\@playwright\test\cli.js test
        if ($LASTEXITCODE -ne 0) { throw 'Desktop browser tests failed.' }
    }
} finally {
    $env:QUASARIX_QA_WIDTH = $OldWidth
    $env:QUASARIX_QA_HEIGHT = $OldHeight
    Pop-Location
}
