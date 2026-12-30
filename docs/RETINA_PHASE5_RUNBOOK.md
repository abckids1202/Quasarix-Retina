# Phase 5 full training

## Data and configuration

The Phase 5 manifest excludes four `no_detectable_fundus` rows from Phase 3. Three were training images and one was in test. The retained counts are 52,927 train, 6,616 validation and 6,615 test. The source manifest and original images remain intact. The excluded rows are recorded in `excluded_quality_rows.parquet`.

Training initializes ResNet-18 from ImageNet. Inputs are resized to 224×224 from the standardized 512×512 images. Training uses horizontal and vertical flips, random rotation over 360 degrees, and mild brightness, contrast and saturation jitter. Validation and test have no random augmentation.

The objective combines cross-entropy with 0.05 label smoothing and a cumulative ordinal binary cross-entropy term with coefficient 0.5. Sample weights use inverse square-root training frequencies, normalized to mean one. Phase 4 already used square-root weights, so this change adds the ordinal objective and smoothing while retaining that weighting.

AdamW uses weight decay 0.0001. The base learning rate is `0.0003 * sqrt(batch / 16)`, with one epoch of warmup and cosine decay to 1% of base. FP16 autocast and gradient scaling are used for training. Validation and final test use FP32 because the first epoch exposed a non-finite FP16 validation batch on this GPU. The original first-epoch checkpoints were backed up before FP32 validation repaired the metrics.

The GPU probe compares batches 16, 32, 48 and 64. It selects a larger batch within 5% of the fastest safe result, subject to memory headroom. The augmented loader benchmark compares 2 and 4 workers. The selected configuration is batch 32 and 4 workers. Larger batches showed no meaningful speed gain in the probe.

## Selection and stopping

Training runs for up to 20 epochs. Early stopping has patience 5 on `0.7 * val_qwk + 0.3 * val_macro_f1`, with a minimum improvement of 0.0001. `best_qwk.pt` tracks the highest validation QWK, using macro F1 to break exact ties. `latest.pt` saves the optimizer and scaler every epoch and every 500 batches for recovery.

After stopping, `training_complete.json` records the selected checkpoint checksum. An exclusive `test_started.json` marker is written before the single final test pass. An interrupted final test is never automatically repeated. The test report is written to `final_test_report.json` in the project report directory.

## PowerShell

The current run uses the paths below. Resume only an interrupted run with the same manifest and settings. The training process requests that Windows stay awake during the run and restores the previous request on exit. It does not change persistent power settings.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$P5 = '.\artifacts\audits\retina-phase5-20261217'
$Run = Join-Path $env:LOCALAPPDATA 'RetinaBench\phase5-full-20261217'
& $Py -u .\scripts\train_retina_phase5.py --report-dir $P5 --run-dir $Run `
  --batch 32 --workers 4 --image-size 224 --seed 42 --resume
```

Omit `--resume` for a new, empty run directory. The manifest audit, batch and loader benchmarks, history and final report are stored under `$P5`. Checkpoints live under `$Run` to avoid OneDrive sync overhead. The test split has 6,615 rows after the requested exclusion. Unknown patient IDs and possible undetected duplicates still limit independence. This is a research model and requires independent validation before clinical use.
