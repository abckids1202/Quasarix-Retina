# RetinaBench binary D5 and D6

## 2026-12-25 completion

D6 completed after four epochs and selected the epoch 1 head-only checkpoint. The saved development evaluation and paired D5 comparison are in the [evaluation report](EVALUATION_REPORT.md). Running the same D6 command again resumes the completed run without additional epochs. Review the results before starting another experiment.

## Research target

The positive class is source DR grade 2–4. The negative class is grade 0–1. Grade 1 includes mild DR, so neither output establishes whether an eye is healthy. This prototype does not diagnose diabetes, exclude other eye disease, assess macular edema, or establish a clinical referral decision. Use the labels “lower severity” and “moderate-or-worse” in reports and demos.

These are **new binary D5/B0 and D6/B1** runs. The earlier five-grade D5 and D6 remain unchanged. The [decision record](ADR-001-BINARY-TARGET.md) explains the change.

## Start in PowerShell

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_binary.ps1 -Stage Prepare
.\scripts\run_retina_binary.ps1 -Stage Check
```

Prepare is repeatable and verifies the reviewed manifest and group audit. Check hashes all train/development cache files, then runs one bounded GPU forward/backward and checkpoint round-trip. It does not update a model. This can take several minutes. The existing prepared manifest is in `%LOCALAPPDATA%\RetinaBench\binary-v2-manifests`. Only train and validation labels are exported. The locked test remains in the original source manifest.

Run the D5 baseline first. It performs validation inference only, using the saved five-grade D2 checkpoint and summing softmax probabilities for grades 2–4.

```powershell
.\scripts\run_retina_binary.ps1 -Stage D5
```

The baseline was completed on 2026-12-25 and its local `binary-d5-b0-v1/metrics.json` exists on this machine. Skip the D5 command if that file is present. Inspect it with the command below. D5 deliberately does not train.

```powershell
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
Get-Content "$Base\binary-d5-b0-v1\metrics.json" -Raw
```

Train D6 after the D5 baseline. This uses a new one-logit head, one frozen-backbone epoch and up to five final-block fine-tuning epochs by default.

```powershell
.\scripts\run_retina_binary.ps1 -Stage D6
```

The default output is `%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42`. Repeat **the same command and settings** after a pause, restart or Ctrl+C to resume from `latest.pt`. It saves at optimizer boundaries every 1,600 images and at epoch boundaries. Work since the last save may be repeated. A six-hour session limit pauses the run; repeat the command to continue. Do not start another GPU training job at the same time.

To evaluate the saved best D6 checkpoint on development data again without training:

```powershell
.\scripts\run_retina_binary.ps1 -Stage Evaluate
```

For a non-default run, pass its exact checkpoint path using `-Checkpoint`. Evaluation creates a timestamped directory with metrics, predictions, calibration bins and known-group bootstrap intervals. It does not score the test set. To inspect training progress, use the following in a second PowerShell window.

```powershell
$Run = Join-Path $env:LOCALAPPDATA 'RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42'
Get-Content "$Run\history.json" -Tail 35
Get-Content "$Run\status.json" -ErrorAction SilentlyContinue
```

## Configuration and selection

Defaults are EfficientNet-B0 initialized from the frozen D2 retinal-trained checkpoint, 384×384 input, batch 4, accumulation 4, effective batch 16, seed 42, AdamW, head learning rate 0.0001 and final-two-block learning rate 0.00001. Frozen batch-normalization statistics stay in evaluation mode. Training uses deterministic mild augmentation from the D1 loader. Validation uses the same resize and normalization without augmentation. BCEWithLogitsLoss receives float targets and raw logits. Sigmoid is used for scoring. Training is unweighted initially. Best checkpoint is selected by validation ROC-AUC with a 0.0001 improvement tolerance and patience 3. The fixed 0.5 decision threshold is exploratory. Any future calibration needs development-only data and a predefined rule.

FP32 is deliberately used because the local GTX 1650 FP16/cuDNN probe returned NaNs. The bounded FP32 check passed. A 64-image disposable benchmark estimated about 1.87 hours per training epoch, excluding validation and checkpoint I/O. Six epochs could take roughly 11–14 hours, with substantial uncertainty. The six-hour session cap requires resuming. Early stopping can shorten the run. See [benchmark evidence](../artifacts/audits/binary-release-20261225/benchmark.json). Compare sensitivity, specificity, balanced accuracy, ROC-AUC, PR-AUC and original-grade/source breakdowns alongside accuracy. D5 exceeded 90% on development at the fixed threshold, with only 75.98% sensitivity. D6 performance and independent performance remain unknown. The development partition has already influenced previous model selection.

## Outputs

* `binary-v2-manifests/train_val.csv` holds the versioned derived labels, original grade and mapping rules. `manifest_record.json` records counts and checksums.
* `binary-d5-b0-v1/metrics.json` and `predictions.csv` hold validation results and scores. Keep predictions private.
* The D6 folder holds `latest.pt` for resumption, `best_auc.pt` for selection, `run_config.json`, `history.json`, `validation_epoch_*.json` and `status.json`.
* `binary-dev-eval-*` holds a separate development evaluation. No test inference command is provided during tuning.
* [Verification evidence](../artifacts/audits/binary-release-20261225/) contains the local preflight and baseline console logs.

## Data and limitations

The reviewed D1 membership has 56,676 train, 6,616 development and 6,615 locked test rows. Train has 41,847 negative and 14,829 positive; development has 4,988 negative and 1,628 positive. The development majority baseline is about 75.39%. The manifest builder checks the prior group audit, known patient and duplicate groups and exact cached-image hashes for split overlap. The 3,749 train-only DDR/DeepDRiD additions lack a Phase 2 group join. Unknown patient IDs and heuristic duplicate checks prevent a guarantee of patient independence. Source label mapping and inherited annotations retain the limitations of the earlier audits. No new labels were inferred from predictions. Test membership is preserved and no test predictions are produced.

## Troubleshooting

* **CUDA required** · Check `.venv-gpu\Scripts\python.exe` and run `& .\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` from the project root. Reinstalling CPU-only PyTorch will not enable CUDA.
* **Out of memory** · Preserve the original run. Try `-Batch 2 -Accumulate 8` for a new run, using the same settings on subsequent resumes. Run `-Stage Check -Batch 2` first.
* **Checksum or missing file** · Stop and inspect the D1 cache, manifest and D2 checkpoint. Do not edit the stored checksums to bypass a failure. Rebuild from the documented D1 intake if needed.
* **Nonempty output or signature mismatch** · Preserve the directory. A changed code or training configuration requires a separate run. Avoid deleting `latest.pt` or replacing checkpoints while a job runs.
* **Laptop restart** · Rerun the same D6 command. A partial `.tmp` is not a checkpoint. Keep the laptop plugged in, prevent sleep during the run and leave enough local disk space for checkpoints.
* **D5 already exists** · Read the existing metrics. The launcher intentionally refuses to overwrite prior evaluation results.

## Release boundary

This runbook prepares research development experiments. Freeze the selected model and threshold before any single final holdout evaluation. The holdout is internal and may contain unknown patient overlap. Independent external validation and permission-cleared public examples remain separate release tasks.
