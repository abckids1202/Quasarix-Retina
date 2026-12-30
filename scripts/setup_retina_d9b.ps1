param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$Py = (Resolve-Path (Join-Path $PSScriptRoot '..\.venv-gpu\Scripts\python.exe')).Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Deps = Join-Path $Base 'tools\d9-hf-deps-v1'
$Model = Join-Path $Base 'models\dinov2-small-ed25f3a'
$Revision = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
$WeightSha = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
if (-not $CheckOnly) {
    if (-not (Test-Path (Join-Path $Deps 'transformers\__init__.py'))) {
        & $Py -m pip install --target $Deps --no-deps 'transformers==4.56.2' 'huggingface-hub==0.34.4' 'tokenizers==0.22.1' 'safetensors==0.6.2' 'regex==2026.12.25'
        if ($LASTEXITCODE -ne 0) { throw 'Isolated dependency installation failed.' }
    }
    New-Item -ItemType Directory -Force -Path $Model | Out-Null
    foreach ($Name in @('config.json', 'preprocessor_config.json', 'model.safetensors')) {
        $Dest = Join-Path $Model $Name
        if (-not (Test-Path $Dest)) {
            $Uri = "https://huggingface.co/facebook/dinov2-small/resolve/$Revision/$Name"
            Invoke-WebRequest -Uri $Uri -OutFile "$Dest.tmp" -UseBasicParsing
            Move-Item -LiteralPath "$Dest.tmp" -Destination $Dest
        }
    }
}
foreach ($Name in @('config.json', 'preprocessor_config.json', 'model.safetensors')) {
    if (-not (Test-Path (Join-Path $Model $Name))) { throw "Missing model file $Name" }
}
$Actual = (Get-FileHash (Join-Path $Model 'model.safetensors') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($Actual -ne $WeightSha) { throw 'DINOv2 weight checksum mismatch. Preserve the file for inspection.' }
$PreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $Deps
    & $Py -c "from transformers import AutoImageProcessor, AutoModel; print('D9b dependencies ready')"
    if ($LASTEXITCODE -ne 0) { throw 'D9b dependency check failed.' }
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
}
Write-Output "D9b model: $Model"
