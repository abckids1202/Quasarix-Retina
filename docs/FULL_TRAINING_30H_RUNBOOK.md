# Full retinal grading training

This experiment trains one ResNet-18 to predict diabetic retinopathy grades 0–4. It is a research model. The earlier baseline achieved 70.4% accuracy and 0.8024 QWK on its 851-image test set. There is no evidence yet that the expanded model will reach 98% accuracy. The final report records actual results, including grade recall and results by source.

## What the pipeline uses

The candidate inventory covers the labeled APTOS, EyePACS, Moredataset, RetinK and archive images found by `prepare_all_retina_candidates.py`. The roughly 340k candidate rows include crops, copies, augmented versions and provisional folder labels. The manifest builder records every candidate, removes unreadable files and conflicts, keeps one copy of each exact file, and groups known identities and likely visual duplicates before splitting. Distinct variants can remain in training. Their weights are reduced according to family size and label provenance. Uncertain labels stay out of validation and test.

The previous validation and test families are protected where the links can be identified. Other source labeled groups are split by source and grade. The perceptual check uses a conservative image hash and center correlation. It can miss rotated or cropped copies, and it can link similar images incorrectly. APTOS lacks patient IDs. The resulting test remains an internal assessment. The old test has already been inspected.

The prepared v2 manifest contains 256,126 training rows, 4,600 validation rows and 4,616 test rows. It accounts for 341,699 candidate rows and retains 265,342 for modeling. The audit excluded 38,325 rows with image family grade conflicts, 2,655 source or exact label conflicts, 21,723 duplicate representations and 13,654 untrusted or linked evaluation rows. It retained 715 of the original 851 test rows. The selected data has 133,455 estimated visual families and 120,851 split groups. These counts depend on the matching rules and do not establish the number of unique patients. No selected split group or exact hash crosses splits.

The earlier `prepared_full_training_v1` directory is an incomplete preparation pass. Use `prepared_full_training_v2` for this run.

The trainer limits unresolved folder and source labels to 20% of the total training sample weight before class weighting. They accounted for about 57% of that weight in the prepared manifest. Every selected training row remains in the loader. This cap is a conservative choice and can be changed with `-UncertainWeightCap`; use the same value when resuming. The actual weights and counts are recorded in `run_config.json`.

## Start training in PowerShell

After preparation has completed, open PowerShell and run the following commands.

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_full_training.ps1 -Mode Train
```

The runner checks CUDA, uses `.venv-gpu`, creates a new timestamped run folder under `artifacts\runs`, and logs to `console.log`. It uses batch size 8, 224-pixel inputs, mixed precision, a maximum of 20 epochs and early stopping after 6 epochs without a sufficient improvement in mean source validation accuracy. Each source contributes equally to this selection score. It lowers the learning rate when that score stalls. It stops at an epoch boundary when the next estimated epoch would exceed 30 hours. Preparation and final evaluation take additional time. The budget is approximate.

## Compare batch sizes

After stopping any existing training run, use the short GPU benchmark below. It reads only training images and does not save a model or change existing runs. It reports measured throughput and estimated training-only time per epoch for batch sizes 4 and 8. Validation and final evaluation take additional time.

```powershell
.\scripts\benchmark_full_batches.ps1
```

Batch size 8 is the default for new full runs. For a checkpoint created with batch size 4, pass `-BatchSize 4` when resuming, together with the original options. A run with no completed epoch has no `last.pt` to resume.

To compare the current batch-8 loader with 2 or 4 workers, main-process CPU thread limits, and larger experimental batches, run the following benchmark after any training has stopped.

```powershell
.\scripts\benchmark_full_pipeline.ps1
```

It tests batch sizes 8, 16 and 32, reports short-sample throughput and CUDA memory, and writes a JSON report under `artifacts\benchmarks`. The worker and thread settings do not change the labels or augmentations. Larger batch sizes can change convergence, so compare validation metrics before adopting them. The benchmark is a speed test and not a training run. It does not establish model quality. The worker tuning follows the [PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

For training, pass a measured worker count, such as `-Workers 2`. A measured CPU thread limit can be passed as `-CpuThreads 1`. Record these settings and use identical values when resuming. The runner records them in the run configuration.

The model selects its checkpoint using validation data. The test is scored after training. The output includes `best.pt`, `last.pt`, `training_history.csv`, `run_config.json`, metrics and predictions for validation and test. The metrics record `accuracy_target` and `meets_accuracy_target` for the 98% goal. Read the reported accuracy together with QWK, per-grade recall and per-source metrics. To select by mean source QWK instead, pass `-Selection mean_source_qwk` at launch and use the same option when resuming.

## Prepare or recover the manifest

Preparation reads and fingerprints the image files and can take substantial time. To run it again when the prepared manifest is missing, use the following command.

```powershell
.\scripts\run_full_training.ps1 -Mode Prepare
```

The default output is `C:\Users\charl\Downloads\Diabetes\prepared_full_training_v2`. Review `full_manifest_summary.json` for split counts, source counts, exclusions and fingerprint limitations. `full_candidate_audit.csv` records each candidate and its disposition. `full_training_manifest.csv` is the input to training. `near_duplicate_links.csv` records additional image links. `fingerprints.sqlite3` caches fingerprints so an interrupted fingerprint scan can resume.

The initial inventory is stored separately under `prepared_all_candidates`. If its scan was interrupted after writing partial files, preserve that directory and use a new `-CandidateDirectory` when preparing. Pass the same directory to subsequent preparation commands. If changing `-PreparedDirectory`, pass it to training and resume as well. Original images remain in place.

## Resume after a restart

Copy the exact run directory printed at launch. Use the same training options as the original run. The default command below assumes you used the defaults above.

```powershell
.\scripts\run_full_training.ps1 -Mode Resume `
  -RunDirectory "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes\artifacts\runs\full-retina-seed42-YYYYMMDD-HHMMSS"
```

Replace the timestamp with the actual folder name. `last.pt` is written after each completed epoch. An interrupted epoch is repeated. Resume checks the manifest hash and training settings. A completed run has already scored its test and cannot be resumed. If the run stopped at the time budget, it is complete.

## Review results

```powershell
& .\.venv-gpu\Scripts\python.exe .\scripts\analyze_fivegrade_run.py `
  --run-dir ".\artifacts\runs\full-retina-seed42-YYYYMMDD-HHMMSS"
```

Use the real folder name. This writes per-source and per-grade summaries into `evaluation_review`. Keep an independent dataset for a future assessment before making claims about new hospitals or clinical use. Inspect label and duplicate audits before relying on any score. A 98% result from a contaminated split would provide little evidence of generalization.
