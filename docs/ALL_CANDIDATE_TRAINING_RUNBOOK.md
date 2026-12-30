# All-candidate five-grade training runbook

Last reviewed: 2026-12-14 (Asia/Jakarta)

This runbook creates a separate manifest from the broader labeled candidate pool under `C:\Users\charl\Downloads\Diabetes`, then trains the existing five-grade ResNet-18 from that manifest. It does not overwrite the selected 51,898-row manifest or any existing run.

## What “all data” means here

The earlier inventory counted about **341,699 labeled image candidates**. That is not 341,699 unique, independently sourced retinal photographs. It includes original photos, alternate crops, copied datasets, augmented derivatives, and some grades inferred from class-folder names. A prior inventory estimated these candidates as follows; the preparation summary is the authoritative count for the files on this computer:

| Candidate source | Earlier inventory count | Label basis |
| --- | ---: | --- |
| APTOS 2019 | 3,662 | APTOS `train.csv` |
| EyePACS resized originals | 35,126 | EyePACS `trainLabels.csv` |
| EyePACS alternate crops | 35,108 | Crop labels joined to EyePACS IDs |
| Moredataset1 | 2,254 | Dataset annotations |
| Moredataset2 APTOS copy | 3,662 | Joined to APTOS IDs |
| Moredataset3 balanced set | 11,045 | Source IDs where joinable; otherwise supplied CSV grade |
| Moredataset4 / RetinK MMRDR-CFP | 11,118 | `RetinKANNOT.csv` |
| `archive (1)` class-folder set | 3,554 | Known source IDs where joinable; otherwise folder name |
| `archive\augmented_resized_V2` | 143,669 | Known IDs where joinable; otherwise grade folder |
| `archive\dr_unified_v2` | 92,501 | Known IDs where joinable; otherwise grade folder |
| **Total candidate rows** | **341,699** | Mixed label certainty and provenance |

The new preparation script writes each candidate and its provenance to `all_labeled_candidates.csv`. It creates `training_manifest.csv` for all readable, grade-labeled rows except explicit source-label conflicts and exact-image hash groups with conflicting grades. Same-grade exact duplicate aliases remain in the training manifest as requested, but their hash groups stay in one split. No source images are moved or deleted.

It cannot make a reliable supervised label from unlabeled images, masks, unrelated images, metadata, or sources with no image-to-label join. Those are not classifier training examples. `archive (2)` had no usable local Messidor image join in the earlier inventory; AGAR300 does not supply the same diabetic-retinopathy grade task. The full raw datasets remain on disk.

Some rows use provisional labels inferred from folder names or supplied mixed-source tables. The split report keeps those rows visibly marked. Do not interpret a score from this pool as proof of 98% accuracy, clinical safety, or performance on new hospitals. Exact hashes are grouped; transformed near-duplicates have not been comprehensively clustered. APTOS has no patient IDs. This is an internal development split, not external validation.

## Step 1 — Let the current run finish

The all-candidate preparation reads and verifies roughly 340,000 images and performs SHA-256 hashing. It can compete with an active training run for storage bandwidth. Finish or safely stop the current 51k-row training run first; the PowerShell helper also refuses to run while it detects `train_combined_multiclass.py` in another Python process.

The current selected run remains under its existing run folder. The new manifest and run folder are separate.

## Step 2 — Open PowerShell in the project

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

The helper uses `.venv-gpu\Scripts\python.exe` when it exists. The CUDA check must report the GTX 1650 and `CUDA available: True` before training begins.

## Step 3 — Prepare the expanded manifest

Run preparation by itself first so you can review the generated counts before committing to a long training run:

```powershell
.\scripts\run_all_candidate_experiment.ps1 -Mode Prepare
```

The output is isolated at:

`C:\Users\charl\Downloads\Diabetes\prepared_all_candidates\`

The preparation can take a long time. Keep the computer plugged in and awake. It reports progress every 10,000 candidate rows. If preparation stops partway through, keep the folder for troubleshooting; do not treat a partial manifest as complete. The script will refuse to overwrite a nonempty preparation folder. To make a fresh preparation, use a new `--output` folder when running the Python script directly.

For example, to retry into a new directory without removing the partial one:

```powershell
$Py = (Resolve-Path ".venv-gpu\Scripts\python.exe").Path
& $Py -u .\prepare_all_retina_candidates.py `
  --root "C:\Users\charl\Downloads\Diabetes" `
  --output "C:\Users\charl\Downloads\Diabetes\prepared_all_candidates_retry1" `
  --seed 42
if ($LASTEXITCODE -ne 0) { throw "Preparation failed; preserve the retry folder and inspect the error." }
```

After a successful retry, pass that directory explicitly to the training runner:

```powershell
.\scripts\run_all_candidate_experiment.ps1 -Mode Train `
  -PreparedDirectory "C:\Users\charl\Downloads\Diabetes\prepared_all_candidates_retry1" `
  -Epochs 15 -Patience 4 -BatchSize 4 -ImageSize 224 -Workers 0 -Seed 42
```

Do not rename or replace a manifest while a training run is using it.

Review the summary:

```powershell
$Summary = Get-Content "C:\Users\charl\Downloads\Diabetes\prepared_all_candidates\preparation_summary.json" -Raw | ConvertFrom-Json
$Summary | Select-Object candidate_rows, training_manifest_rows, training_split_counts, training_source_counts, training_grade_counts, label_status_counts, source_conflict_rows, exact_duplicate_label_conflict_rows, unreadable_rows, missing_labeled_images, same_grade_exact_duplicate_alias_rows_retained
```

Confirm that the manifest has roughly 300k-plus eligible rows, all five grades appear in train/validation/test, and source/status counts look plausible. The helper refuses to start unless at least 250,000 eligible rows and 175,000 training rows are reported.

Files created by preparation:

- `all_labeled_candidates.csv` — every joined candidate row, including rows later excluded and the label/provenance fields.
- `training_manifest.csv` — the complete eligible five-grade manifest for the trainer.
- `excluded_conflicts_and_unreadable.csv` — rows excluded for source label conflicts, exact-hash grade conflicts, or unreadable image files.
- `exact_duplicate_groups.csv` — exact SHA-256 groups, source paths, grades, and conflict flags.
- `unreadable_images.csv` and `missing_labeled_images.csv` — data-quality exceptions.
- `preparation_summary.json` — counts and limitations for the run record.

## Step 4 — Train on the expanded manifest

Once the summary looks right and the current 51k run has finished, launch:

```powershell
.\scripts\run_all_candidate_experiment.ps1 -Mode Train -Epochs 15 -Patience 4 -BatchSize 4 -ImageSize 224 -Workers 0 -Seed 42
```

The runner checks the manifest counts, verifies CUDA, creates a timestamped directory under `artifacts\runs`, and saves output to `console.log`. It trains the supplied five-grade labels (0–4) and selects the checkpoint by validation quadratic weighted kappa (QWK). The held-out internal test is scored once at the end.

The prior 50,184 training rows produced 12,546 batches per epoch at batch size 4. A roughly 340k-row manifest with a 70% training share will have about 59,000–60,000 batches per epoch: approximately **4.8 times the batches per epoch**. Fifteen epochs could take several days on a GTX 1650, depending on image decode and disk speed. The trainer saves resumable checkpoints after each completed epoch, so a restart during an epoch means that epoch will be repeated.

Do not lower the batch size during a run and try to resume it: resume checks that settings and the manifest match. If memory errors occur, make a new run with batch size 2 and a new output directory. The current trainer does not use mixed precision, so this plan favors a stable baseline over a code change to speed training.

## Optional — prepare and train in one command

After the current run completes, this does preparation if the expanded manifest is missing, reviews its row-count gate, and immediately starts training:

```powershell
.\scripts\run_all_candidate_experiment.ps1 -Mode All -Epochs 15 -Patience 4 -BatchSize 4 -ImageSize 224 -Workers 0 -Seed 42
```

Use the separate Prepare and Train steps above if you want to inspect the counts first.

## Step 5 — Resume after an interruption

Copy the exact run folder printed when training started. Keep the same manifest and all training settings:

```powershell
.\scripts\run_all_candidate_experiment.ps1 `
  -Mode Resume `
  -RunDirectory "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes\artifacts\runs\all-candidates-fivegrade-seed42-YYYYMMDD-HHMMSS" `
  -Epochs 15 -Patience 4 -BatchSize 4 -ImageSize 224 -Workers 0 -Seed 42
```

Replace the example timestamp with the real folder name. Resume requires `last.pt`. If the run has already stopped by early stopping, the trainer reloads its best checkpoint and completes final scoring.

## Step 6 — Review and archive the result

In the run directory, preserve:

- `best.pt` — selected using validation QWK.
- `last.pt` — last completed epoch and optimizer state for resuming.
- `run_config.json` — settings, manifest hash, split sizes, and sources.
- `training_history.csv` and `console.log`.
- `validation_metrics.json`, `test_metrics.json`, and both prediction CSVs.

Report five-grade QWK, accuracy, macro-F1, balanced accuracy, per-grade recall, and the confusion matrix. Keep the all-candidate summary beside the run record. Because duplicate aliases and provisional labels are included, compare this experiment against the 51.9k selected-source baseline and later evaluate on an untouched independent dataset before making claims about generalization.
