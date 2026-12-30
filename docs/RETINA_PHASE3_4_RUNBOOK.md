# Retinal Phases 3 and 4

Phase 3 creates a local standardized copy of the passed Phase 2 split. Phase 4 runs one training epoch and evaluates validation only. The test split is reserved. No source images are overwritten.

## Phase 3

The preprocessing script checks each source SHA-256, applies EXIF orientation, crops dark outer margins, pads to a 512×512 square and applies mild local contrast adjustment. It saves RGB JPEGs at quality 92 with 4:4:4 chroma. The adjustment is `clip(1.5 × image − 0.5 × GaussianBlur(image) + 64)` and pixels outside the detected fundus are kept black. This transformation may alter subtle features and should be assessed on validation and external data.

Four readable EyePACS images were nearly black and had no detectable fundus. They are retained as padded images without contrast enhancement and marked `no_detectable_fundus` in `quality_flag`. Three belong to training and one to the held-out test split. The requested sanity run retains the three training rows. Review and exclude ungradable images from future clinical training and evaluation according to a documented quality policy.

Images and the resumable SQLite journal live under `%LOCALAPPDATA%\RetinaBench\phase3-20261216` to avoid OneDrive sync traffic. The manifest and reports live in the project under `artifacts/audits/retina-phase3-20261216`. The journal records successful outputs. Re-running the same command resumes missing outputs. The validator independently checks every output's hash, decoding, dimensions and unchanged split metadata.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$P2 = '.\artifacts\audits\retina-phase2-retry-phash-20261216'
$P3 = '.\artifacts\audits\retina-phase3-20261216'
$Images = Join-Path $env:LOCALAPPDATA 'RetinaBench\phase3-20261216'
& $Py -u .\scripts\prepare_retina_phase3.py --manifest "$P2\phase2_split_manifest.parquet" `
  --gate "$P2\gate2_validation.json" --image-root $Images --report-dir $P3 --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Preprocessing failed. Inspect phase3_errors.json if present.' }
& $Py -u .\scripts\validate_retina_phase3.py --report-dir $P3 --source-manifest "$P2\phase2_split_manifest.parquet" --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Output verification failed.' }
& $Py -u .\scripts\benchmark_retina_phase3.py --report-dir $P3 --batch 16 --image-size 224
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed.' }
```

The benchmark measures raw file reads, DataLoader throughput with 0 and 2 workers, and synthetic GPU training throughput. It samples training only. The report flags a possible I/O bottleneck when both raw reads and the loader are slower than the synthetic GPU. Short warm-cache measurements can differ from full-epoch throughput.

## Phase 4

The sanity run uses ImageNet-pretrained ResNet-18, 224×224 inputs from the standardized images, deterministic horizontal flips on training only, FP16 AMP and class-weighted focal loss with gamma 2. Class weights use square-root inverse training frequency. AdamW uses learning rate 0.0003. Validation is unaugmented. The held-out test split is never evaluated.

```powershell
$Bench = Get-Content "$P3\phase3_io_benchmark.json" -Raw | ConvertFrom-Json
$Run = Join-Path $env:LOCALAPPDATA 'RetinaBench\phase4-sanity-20261216'
& $Py -u .\scripts\run_retina_phase4.py --report-dir $P3 --run-dir $Run `
  --batch $Bench.batch_size --image-size $Bench.image_size --workers $Bench.selected_workers --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Gate 4 failed or the run was interrupted. Inspect the report and checkpoint.' }
```

`latest.pt` is saved every 500 batches and after the epoch. To resume an interrupted run, repeat the command with `--resume` and the same settings. The report is `phase4_sanity_report.json` in the Phase 3 report directory. It contains the confusion matrix with true grades as rows, per-grade precision, recall and F1, accuracy, QWK and gate checks. Gate 4 requires a saved checkpoint, a completed epoch without a loader error or OOM, and positive recall for every grade. A failed gate requires diagnosis before any multi-epoch run.

One epoch is a pipeline sanity check. It does not establish clinical performance or external generalization. Patient IDs remain unknown for 18,645 rows in the split.

## December 16 results

Phase 3 verified all 66,162 JPEGs with zero corrupt outputs. The standardized images occupy 4,215,773,037 bytes. Two DataLoader workers reached 376.9 images/sec in the short benchmark, compared with 25.9 images/sec for synthetic GPU training. Raw reads reached 9,472 images/sec. Sharding was unnecessary for this run.

Phase 4 completed one epoch on the GTX 1650 in about 32.5 minutes, followed by about 63 seconds of validation. Peak allocated CUDA memory was 1,471 MiB. The checkpoint was reopened and verified. Gate 4 passed with positive recall for all grades. Validation accuracy was 67.61%, QWK 0.6523 and macro F1 0.4496. Grade 1 recall was 17.88%, a clear area for improvement. The held-out test set was not evaluated.

See `phase4_sanity_report.json` for the confusion matrix and per-class metrics, and `phase4_checkpoint_verification.json` for the checkpoint checksum. The model is a one-epoch research checkpoint. Gate 4 passing does not establish clinical readiness.
