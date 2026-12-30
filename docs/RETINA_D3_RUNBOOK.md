# D3 · PowerShell experiments

## Start

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d3.ps1 -CheckOnly
```

The check verifies CUDA, the manifest checksum, cache file existence, training and validation counts, and the frozen initialization checksum. It does not train or score the test split. The cache check does not rehash every image.

## Run the loss comparison

```powershell
.\scripts\run_retina_d3.ps1 -Trial Loss -Epochs 1
.\scripts\review_retina_d3.ps1 -Details
```

`Loss` runs Control, A and B sequentially. All start from the same frozen D1 epoch-2 checkpoint with a fresh optimizer and matching schedule. Control uses weighted, smoothed cross-entropy plus ordinal loss. A removes class weights. B uses plain cross-entropy, removing weighting, smoothing and the ordinal term. B compares the complete objective change, and the result cannot isolate the ordinal term alone.

Individual runs are available with `-Trial Control`, `-Trial A` or `-Trial B`. Each validates after every epoch. Two epochs can be selected with `-Epochs 2`. A two-epoch run has its own directory and schedule and starts from the frozen initialization.

## Resolution comparison

```powershell
.\scripts\run_retina_d3.ps1 -Trial Resolution -Epochs 1
.\scripts\review_retina_d3.ps1 -Details
```

R384 and R512 use the same D1 checkpoint, plain cross-entropy, seed and training budget. They differ in input size. Run one with `-Trial R384` or `-Trial R512` if needed.

## Backbone comparison

```powershell
.\scripts\run_retina_d3.ps1 -Trial Backbone -Epochs 1
.\scripts\review_retina_d3.ps1 -Details
```

B0 and ConvNeXt-Tiny both start from ImageNet weights with new five-grade heads and use plain cross-entropy at 384 pixels. They do not use the D1 task-trained initialization. Torchvision may download ImageNet weights on first use. This comparison can take longer and use more disk space. Review the loss and resolution results before spending time here.

## Checkpoints and resumption

Each run is stored under `%LOCALAPPDATA%/RetinaBench/d3-<trial>-e<epochs>-m<microbatch>-seed42`. It contains `latest.pt`, `best_qwk.pt`, `best_accuracy.pt`, `history.json`, `validation_epoch_*.json` and `status.json` as applicable. The review command prints all epochs and, with `-Details`, per-grade metrics and confusion matrices.

Rerun the same command to resume. Completed trials are not retrained. The session limit defaults to six hours per trial. A pause ends the stage and requires the same command to resume. Checkpoints are written atomically during training. A crash can lose progress since the last checkpoint. Keep the output folder and ensure adequate free disk space.

The default microbatch is 2 with gradient accumulation of 2 for an effective batch of 4. If GPU memory runs out, use `-MicroBatch 1` for a separate run with accumulation of 4. Use the same microbatch for both sides of a comparison. Stop other GPU trainers before starting. `-Workers 0` can help if Windows DataLoader workers fail.

The 90% accuracy target remains unverified. Review accuracy, QWK, macro F1 and all grade recalls together. D3 does not evaluate the held-out test split. Repeated validation selection can overfit the validation set. The experiments grade diabetic retinopathy in research images and are not validated for clinical use.

## 2026-12-23 results review

One-epoch Control scored 77.37% accuracy, A 80.58%, and B 80.55%. A and B had grade 3 recall of 37.10% and 35.89% respectively. R384 repeated B's recipe and scored 80.55%. R512 was still running at inspection. The high grade-0 recall reflects class imbalance and does not establish 90% overall accuracy. Review QWK, macro F1 and every grade recall before selecting a checkpoint.

The recent archive folders contain identical Messidor-2 labels without matching image files by filename in the inspected download tree. The FGADR repository folder contains documentation. Obtain licensed source images and audit overlap before incorporating either dataset.

## 2026-12-24 intake follow-up

R512 completed with 80.86% accuracy, 0.8047 QWK and 60.61% macro F1. See the [new dataset intake review](RETINA_NEW_DATA_INTAKE.md) before changing the D3 manifest. FDR26 has 2,777 distinct single-label candidates after exact-hash screening, with unresolved provenance, scale and patient-grouping checks. Keep the current held-out test locked. The audit does not launch training.

The later [D4 intake](RETINA_D4_INTAKE_RUNBOOK.md) verified the official FDR26 image archive and conservatively screened 1,740 train-only candidates. D3 data and checkpoints remain unchanged.
