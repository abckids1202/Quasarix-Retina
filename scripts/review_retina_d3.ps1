param([switch]$Details)
$ErrorActionPreference = 'Stop'
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Results = foreach ($Run in Get-ChildItem -LiteralPath $Base -Directory -Filter 'd3-*-seed42') {
    $History = Join-Path $Run.FullName 'history.json'
    if (Test-Path -LiteralPath $History) {
        $Rows = Get-Content -LiteralPath $History -Raw | ConvertFrom-Json
        foreach ($Row in $Rows) {
            [pscustomobject]@{
                Run = $Run.Name
                Epoch = $Row.epoch
                Accuracy = '{0:N2}%' -f (100 * $Row.val_accuracy)
                QWK = '{0:N4}' -f $Row.val_qwk
                MacroF1 = '{0:N2}%' -f (100 * $Row.val_macro_f1)
            }
        }
    }
}
if ($Results) { $Results | Format-Table -AutoSize } else { Write-Output 'No completed D3 validation epochs yet.' }
if ($Details) {
    foreach ($Run in Get-ChildItem -LiteralPath $Base -Directory -Filter 'd3-*-seed42') {
        foreach ($File in Get-ChildItem -LiteralPath $Run.FullName -Filter 'validation_epoch_*.json' | Sort-Object Name) {
            $Validation = Get-Content -LiteralPath $File.FullName -Raw | ConvertFrom-Json
            Write-Output "$($Run.Name) $($File.Name)"
            foreach ($Grade in 0..4) {
                $Metrics = $Validation.per_class.PSObject.Properties[[string]$Grade].Value
                [pscustomobject]@{ Grade = $Grade; Support = $Metrics.support; Precision = '{0:N2}%' -f (100 * $Metrics.precision);
                    Recall = '{0:N2}%' -f (100 * $Metrics.recall); F1 = '{0:N2}%' -f (100 * $Metrics.f1) }
            }
            Write-Output 'Confusion matrix, rows = actual grades 0–4, columns = predicted grades 0–4'
            foreach ($Row in $Validation.confusion_matrix) { Write-Output ($Row -join ' ') }
        }
    }
}
