# Binary experiments after D6

## Findings · 2026-12-25

The inexpensive comparison used the saved D5 and D6 checkpoints on the same 6,616 development images. Original scores were reproduced within tolerance. A deterministic known-group hash split assigned 3,342 images to calibration and 3,274 to check. Both portions had already been exposed to earlier model selection, so the check is exploratory. No test inference occurred.

| Check method, threshold 0.5 | Accuracy | Sensitivity | Specificity | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| D5 | 91.36% | 76.84% | 96.84% | 0.95068 |
| D6 | 91.51% | 78.95% | 96.25% | 0.95974 |
| D5/D6 mean | 91.69% | 78.17% | 96.80% | 0.95997 |
| D5 flip TTA | 91.72% | 77.06% | 97.26% | 0.95138 |
| D6 flip TTA | 91.66% | 79.07% | 96.42% | 0.95983 |
| D5/D6 mean with flip TTA | 91.84% | 78.06% | 97.05% | 0.96003 |

The ensemble with TTA gained 0.34 percentage points of check accuracy over D6 at 0.5. The paired known-group bootstrap interval was −0.30 to +0.89 points. Its sensitivity was slightly lower and inference requires four model passes. The other accuracy intervals also include zero. D6 remains the simpler provisional candidate.

Thresholds maximizing calibration accuracy did not improve check accuracy over the corresponding 0.5 settings. For example, D6's 0.5543 threshold tied 91.51% accuracy while sensitivity fell to 77.51%. A calibration target of 90% sensitivity gave 89.53% sensitivity and 89.31% specificity on the check partition. These thresholds are exploratory and remain unfrozen.

Evidence · [comparison report](../artifacts/audits/binary-release-20261225/cheap-experiments-report.json), [original resolution audit](../artifacts/audits/binary-release-20261225/d6-original-resolution.json).

## Error review

On the full reused development set, 315 of 347 false negatives were grade 2. Of 204 false positives, 126 were grade 1. EyePACS and its cropped views accounted for 264 false negatives; those views are related. D5 and D6 disagreed on 246 images, with 117 correct only for D5 and 129 correct only for D6. Reaching 95% accuracy on this population would require 221 net additional correct predictions.

The standardized cache is 512×512. Original headers were available for 6,241 of 6,616 images. The remaining 375 archive-alias rows lacked accessible original headers. Resolution, brightness, contrast and sharpness vary with source and grade. The observed quality proxies cannot establish cause or clinical gradability. There were 165 errors in the D6 confidence 0.9–1.0 bin. Review representative grade 1/2 disagreements with qualified graders before changing labels.

## Optional D7 controlled trial

D7 starts from the same D2 initialization and seed as D6. The sole objective change is BCE positive weight `sqrt(N_negative/N_positive)`, capped to [1, 2]. The reviewed training counts give 1.6799. This may improve sensitivity at the expense of specificity or raw accuracy. D7 does not promise 95% accuracy. Its checkpoint selection remains validation ROC-AUC. The default architecture, resolution, optimizer, stages and learning rates match D6.

The bounded GPU integration and synthetic resume tests passed. Full D7 training has not started. For a short two-epoch comparison, run from the project root.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_binary_d7.ps1 -CheckOnly
.\scripts\run_retina_binary_d7.ps1 -Epochs 2
```

Two epochs include one head-only and one final-block epoch. Expect roughly 4–5 hours on the prior short benchmark, with substantial variation. Repeat the identical `-Epochs 2` command to resume. The six-hour session cap pauses longer runs. Omit `-Epochs 2` for the separate default six-epoch budget.

Evaluate the saved two-epoch best checkpoint on development data only.

```powershell
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
.\scripts\run_retina_binary.ps1 -Stage Evaluate -Checkpoint "$Base\binary-d7-weighted-e2-h1-m4-a4-p3-seed42\best_auc.pt"
```

Compare AUC, sensitivity, specificity, grade 2 recall and per-source results with D6. Use a separately defined calibration policy for threshold comparisons. Preserve the locked test and avoid choosing a model based on it.

## Reproduce the inexpensive comparison

The following command creates a new private local output folder. It uses saved development predictions and runs inference for original and flipped images. No training is performed.

```powershell
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Out = Join-Path $Base ('binary-cheap-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Py -u .\scripts\experiment_retina_binary_cheap.py `
  --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
  --init "$Base\efficientnet-d2-low-lr\best_qwk.pt" `
  --candidate "$Base\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt" `
  --baseline-predictions "$Base\binary-d5-b0-v1\predictions.csv" `
  --candidate-predictions "$Base\binary-dev-eval-20261225-223737-043\predictions.csv" `
  --output $Out
```

Keep `private_predictions.csv` local. The aggregate report is safe to review without per-image identifiers. The pinned evaluation folder must correspond to the selected D6 checkpoint.
