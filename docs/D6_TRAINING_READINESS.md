# Binary D6 readiness · 2026-12-25

## Completion update

D6 completed after four epochs. Epoch 1 was selected by validation ROC-AUC. See the [evaluation report](EVALUATION_REPORT.md) for measured results and remaining limitations. The original preflight record below describes the state before training.

## Status

**Conditionally ready** for a research development run. D5/B0 validation inference completed. D6/B1 training has not been launched. No clinical performance or independent validation has been established.

The original five-grade D5 WCE and D6 SWCE completed previously and remain untouched. The new binary experiment names and directories are separate. D2 was selected for its strong reported QWK and macro F1 among comparable historical candidates. The exact initialization is `%LOCALAPPDATA%/RetinaBench/efficientnet-d2-low-lr/best_qwk.pt`, SHA-256 `f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f`. It is a retinal-fine-tuned ImageNet EfficientNet-B0.

## Dataset and exposure

The binary-v2 manifest has 56,676 training and 6,616 development images. Grade 0–1 maps to 0, grade 2–4 to 1. Counts are 41,847 / 14,829 for training and 4,988 / 1,628 for development. The training negative-to-positive ratio is 2.82. The original 6,615-row internal test remains locked. No test predictions were generated. Earlier audits excluded ungradable and unresolved rows and collapsed reviewed duplicate groups; the 3,749 train-only DDR/DeepDRiD additions lack Phase 2 group joins. Known group and exact cached-hash overlap checks passed. Unknown patient IDs, heuristic duplicate detection and inherited source mappings limit confidence in independence and labels. New datasets were not added.

The manifest record and checksums are in [verification evidence](../artifacts/audits/binary-release-20261225/manifest_record.json). The train/validation manifest SHA-256 is `e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`.

## D5 result

At a fixed 0.5 threshold, [D5 validation](../artifacts/audits/binary-release-20261225/d5-validation-metrics.json) produced 91.49% accuracy, 75.98% sensitivity, 96.55% specificity, 86.27% balanced accuracy, 0.9459 ROC-AUC and 0.8943 PR-AUC. TP 1,237, TN 4,816, FP 172, FN 391. Grade 2 correct classification was 67.72%. The majority baseline was 75.39%. These are reused development results. D2 was selected using this partition. The 90% accuracy figure alone does not establish reliability.

## D6 configuration

EfficientNet-B0 with a new one-logit head, 384px input, FP32, batch 4, accumulation 4, seed 42, AdamW. One frozen-backbone epoch followed by final-two-block fine-tuning, maximum six epochs. Head LR 1e-4 and fine-tune LR 1e-5. Unweighted BCEWithLogitsLoss. Select by validation ROC-AUC with 1e-4 improvement tolerance and patience 3. Evaluate sensitivity and specificity at 0.5 alongside AUC and source/grade breakdowns. No test scoring or automatic calibration.

## Verification

Passed · Manifest checksums, original-grade mapping, known-group split checks, full train/development cache SHA-256, GPU FP32 forward/backward, finite gradients, checkpoint round trip, metric fixture and CPU synthetic pause/resume tests. The [GPU check](../artifacts/audits/binary-release-20261225/check.log) observed 153 MiB peak allocated for one batch. The [bounded benchmark](../artifacts/audits/binary-release-20261225/benchmark.json) observed about 182 MiB during fine-tuning and 8.39 images/sec including loader startup. Estimated training-only time is about 1.88 hours per epoch. Validation and checkpoint I/O add time.

Failed and resolved · FP16 with cuDNN produced non-finite outputs and gradients in the local probe. FP32 with cuDNN passed. Disabling cuDNN also passed a bounded FP16 probe, but that slower path is not the default.

Unverified · Full D6 training, its actual runtime and metrics, calibration, independent external validation and clinical suitability. The synthetic resume test does not guarantee bitwise reproducibility on GPU. The 4GB GPU must be checked again if settings change.

## Manual launch and resume

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_binary.ps1 -Stage D6
```

Repeat the same command to resume. See the [runbook](BINARY_TRAINING_RUNBOOK.md) for evaluation, alternate settings and troubleshooting.
