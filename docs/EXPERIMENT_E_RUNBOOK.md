# E1 · Source-weighted binary pilot

E1 is a bounded one-pass experiment. It compares source-weighted BCE against the completed D11 fine384 binary control, using the same 2,049 training rows, D6 initialization, seed, resolution and optimizer schedule. The selected sample contains only direct-source candidates. This limits generalization.

The [E1 configuration](../configs/retina_e1.json) uses inverse-square-root source frequency, clips before normalizing the mean weight to one, and leaves labels unchanged. It does not balance grades or oversample. D6 remains the provisional baseline.

## PowerShell setup

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Man = Join-Path $Base 'binary-v2-manifests'
$Plan = Join-Path $Base 'd11-plan-v1'
$Cache = Join-Path $Base 'd1-data\cache'
$Ckpt = Join-Path $Base 'binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt'
$E1 = Join-Path $Base 'e1-source-weighted-384-pilot-v1'
$D6 = Join-Path $Base 'binary-dev-eval-20261225-223737-043\predictions.csv'
$Fine384 = Join-Path $Base 'd11-fine-384-v1\predictions.csv'
```

## Optional disposable smoke

```powershell
& $Py scripts/run_retina_e1.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --smoke
if ($LASTEXITCODE -ne 0) { throw 'Smoke failed.' }
```

## Manual pilot

This starts the bounded training run and scores development only. Rerun the same command to resume from `latest.pt` at the last saved optimizer boundary. Keep the code, config and input files unchanged. Do not run multiple trainers against the same output.

```powershell
& $Py -u scripts/run_retina_e1.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $E1 --confirm-pilot
if ($LASTEXITCODE -ne 0) { throw 'E1 stopped. Preserve the output and rerun to resume.' }
```

## Compare after completion

```powershell
& $Py scripts/compare_retina_boundary.py --manifests $Man --baseline $Fine384 --candidate "$E1\predictions.csv" --output "$Base\e1-vs-fine384-v1.json"
if ($LASTEXITCODE -ne 0) { throw 'Matched comparison failed.' }
& $Py scripts/compare_retina_boundary.py --manifests $Man --baseline $D6 --candidate "$E1\predictions.csv" --output "$Base\e1-vs-D6-v1.json"
if ($LASTEXITCODE -ne 0) { throw 'D6 comparison failed.' }
```

The comparison uses calibration-only operating thresholds, paired known-group intervals and descriptive matched-specificity grade 2 recall. Review the source breakdown before any expansion. Check-label matched thresholds cannot be used for deployment. Reports refuse to overwrite prior reports. No locked-test inference is available.

## E1 completion
E1 completed and failed promotion. See [E2 runbook](EXPERIMENT_E2_RUNBOOK.md) for the bounded boundary-ranking comparison.
