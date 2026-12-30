# E2 · Grade-boundary ranking pilot

## Rationale

E1 did not pass promotion. On full reused development at threshold 0.5 it scored 91.58% accuracy, 79.61% sensitivity, 95.49% specificity and 0.95613 AUC. D6 scored 91.67%, 78.69%, 95.91% and 0.95631. At matched check specificity E1 and fine384 detected 470/615 and 471/615 grade 2 cases. Their paired recall difference interval was −1.13 to +0.54 pp. E1 corrected two and introduced two errors against fine384 at calibration-selected thresholds. [E1 versus control](../artifacts/audits/binary-e1-20261227/e1-vs-fine384.json), [E1 versus D6](../artifacts/audits/binary-e1-20261227/e1-vs-D6.json).

E2 tests whether a within-source grade 1/2 ranking term improves the binary boundary. It uses the same 2,049 training images for two arms. A deterministic order pairs distinct known groups from the same source where possible, producing 185 planned pairs. All remaining images are included once. Both arms use identical ordering and augmentation. Control uses BCE, rank adds 0.25 times softplus of the grade 1 logit minus the grade 2 logit on eligible pairs. The ranking term is a hypothesis and may amplify noisy labels.

The [configuration](../configs/retina_e2.json) fixes 384px, batch 2, accumulation 4, seed 42, FP32 and one pass. Both start from the same D6 checkpoint. No locked-test data is used. Checkpoint and optimizer state are saved at optimizer boundaries.

## Manual reproduction

Use separate output directories for a new run. Rerun the same command to resume an interrupted arm. Keep code, config and inputs unchanged.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$R = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Man = "$R\binary-v2-manifests"
$Plan = "$R\d11-plan-v1"
$Cache = "$R\d1-data\cache"
$Ckpt = "$R\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt"
& $Py -u scripts/run_retina_e2.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output "$R\e2-boundary-control-pilot-v1" --arm control --confirm-pilot
if ($LASTEXITCODE -ne 0) { throw 'Control stopped.' }
& $Py -u scripts/run_retina_e2.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output "$R\e2-boundary-rank-pilot-v1" --arm rank --confirm-pilot
if ($LASTEXITCODE -ne 0) { throw 'Rank stopped.' }
```

Compare the two prediction files with `scripts/compare_retina_boundary.py`. Use a new report path and apply the [promotion rules](BOUNDARY_D11_D12_DECISION.md). The candidate must also be compared with D6. Development is reused and all matched-specificity check thresholds are descriptive. A pass permits further research review only.

## Completion · 2026-12-27
Both arms completed. Ranking is NO-GO for scaling. At matched check specificity both arms detected 472/615 grade 2 cases. The paired difference interval was -0.93 to +0.68 pp. Calibration-threshold errors were 279 for ranking and 282 for control, with 275 for D6. AUC delta versus control was -0.000186. [Paired comparison](../artifacts/audits/binary-e2-20261227/rank-vs-control.json), [D6 comparison](../artifacts/audits/binary-e2-20261227/rank-vs-D6.json), [full summary](../artifacts/audits/binary-e2-20261227/full-development-summary.json).
