# D4 FDR26 intake and comparison

## Status and scope

The 2026-12-24 intake is for a research comparison. It adds screened FDR26 images to training only. The original D1 validation and held-out test rows are unchanged. No clinical deployment or accuracy claim follows from this intake.

The official [FDR26 release](https://zenodo.org/records/23101200) lists CC BY 4.0. Cite the release and retain attribution when redistributing. The original ZIP was downloaded, checked against its published MD5, and retained at `%LOCALAPPDATA%\RetinaBench\source_archives\Fundus_FDR26_zenodo_v3.zip`. All 3,000 local images match the official ZIP by SHA-256, and the metadata matches the published checksum.

The spreadsheet's numeric and named grades agree. The documented ALFEDIAM stages share the five target grade names. This is a provisional crosswalk for research, pending clinical review of grading criteria. The available metadata lacks a verified patient identifier. Age, sex and diabetes type cannot establish patient identity. FDR26 is training-only and cannot serve as an independent test cohort.

## Screening results

Of 2,999 exact filename-to-label joins, 62 conflicting exact-hash groups were excluded and 98 extra rows in nonconflicting groups collapsed. One metadata row and one image did not join. Of 2,777 remaining distinct single-label images, 431 were flagged as possible D1 overlaps and 606 as possible within-FDR matches. These are conservative pHash flags, not confirmed duplicates. Eight orientations were compared against original pHashes for all 69,907 frozen D1 rows, including DDR and DeepDRiD. Unflagged candidates are not proof of patient independence or absence of all transformed duplicates.

The remaining 1,740 standardized images have grades 0–4 of 302 / 371 / 301 / 378 / 388. D4 contains 58,416 train, 6,616 validation and 6,615 test rows. Every standardized cache file was verified against its manifest SHA-256. D1 rows remain unchanged. No test inference was performed.

## Other sources

The [BMRD release](https://data.mendeley.com/datasets/959whsbc6v/1) describes four levels. Its 896 local DR-level rows contain 45 conflicting exact-hash groups. No reliable five-grade crosswalk was found. Keep it quarantined until the authors or qualified graders provide one. Other disease folders cannot be assumed to be grade 0.

All 600 local SRahim images match the [pinned upstream Git tree](https://github.com/SRahimDR/DR-image-dataset/tree/53a2a3aa600cca163d08948fa5ad6ea8ba8ac1b2). The README describes ICDR and academic use with attribution. Seven ADED files lack a five-grade mapping; two conflicting hash groups remain among the other 593 rows. It was excluded from D4 pending a complete overlap and rights review.

The multi-class ZIP appears augmented, MAPLES-DR derives from Messidor, and Retinal-Lesions derives from EyePACS. Their existing copies do not establish new independent training examples. See [intake review](RETINA_NEW_DATA_INTAKE.md).

## Run or resume the comparison

From the project root in PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d4.ps1 -CheckOnly
.\scripts\run_retina_d4.ps1 -Epochs 1 -MicroBatch 2 -Workers 1
```

The second command resumes the same run if interrupted. It uses the D3 B cross-entropy recipe and frozen D2 initialization with the D4 training set. The trainer prints `D3 B` because the implementation is shared. Results and resumable checkpoints live in `%LOCALAPPDATA%\RetinaBench\d4-fdr-b-e1-m2-seed42`. The frozen initialization is `%LOCALAPPDATA%\RetinaBench\d2-init\best_qwk.pt`. No test evaluation is implemented in this command.

Compare validation accuracy, QWK, macro F1, and each grade's recall with `%LOCALAPPDATA%\RetinaBench\d3-B-e1-m2-seed42\validation_epoch_001.json`. A single epoch is an exploratory comparison. Additional training rows change the number of optimizer steps, so the effect cannot be attributed solely to image content.

## Rebuild evidence

The reports are in `artifacts/audits/new-retina-intake-20261224`. The build is already complete. The commands below use a new output location for screening and validation. Existing source files are read-only. D4 uses NTFS hardlinks to the D1 cache and must be built on the same volume.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Root = Join-Path $env:USERPROFILE 'Downloads\Diabetes'
$D1 = Join-Path $env:LOCALAPPDATA 'RetinaBench\d1-data'
$Audit = '.\artifacts\audits\new-retina-intake-20261224'
& $Py -u .\scripts\verify_fdr26_release.py --images "$Root\Fundus_FDR26\images" `
  --archive "$env:LOCALAPPDATA\RetinaBench\source_archives\Fundus_FDR26_zenodo_v3.zip" --output "$Audit\fdr26-recheck.json"
& $Py -u .\scripts\screen_fdr26_intake.py --root $Root --d1 $D1 `
  --verification "$Audit\fdr26-recheck.json" --output "$Audit\fdr26-screen-recheck"
& $Py -u .\scripts\build_retina_d4_data.py --d1 $D1 --screen "$Audit\fdr26-screen-recheck" `
  --output "$env:LOCALAPPDATA\RetinaBench\d4-fdr-rebuild" --workers 4
& $Py -u .\scripts\validate_retina_d4_data.py --d1 $D1 `
  --d4 "$env:LOCALAPPDATA\RetinaBench\d4-fdr-rebuild" --output "$Audit\d4-recheck.json"
```

Stop if a command returns a nonzero exit code. Choose fresh report names on subsequent runs. A partial build can resume with identical inputs.

## 2026-12-24 · Completed one-epoch comparison

| Validation metric | D3 B | D4 FDR26 |
| --- | ---: | ---: |
| Accuracy | 80.55% | 80.83% |
| QWK | 0.8072 | 0.8084 |
| Macro F1 | 62.42% | 61.69% |
| Grade 0 recall | 93.71% | 94.35% |
| Grade 1 recall | 43.01% | 39.82% |
| Grade 2 recall | 59.56% | 61.11% |
| Grade 3 recall | 35.89% | 30.24% |
| Grade 4 recall | 70.40% | 72.56% |

The D4 accuracy increased by 0.29 percentage points while macro F1 fell by 0.74 points. Grade 1 and grade 3 recall fell. The change does not establish a reliable improvement. Both checkpoints used the same initialization, architecture, loss, seed, batch settings and runner code. D4 used more training steps. This is a single exploratory comparison on a reused validation set.

The D4 checkpoint is at `%LOCALAPPDATA%\RetinaBench\d4-fdr-b-e1-m2-seed42\best_qwk.pt` with SHA-256 `53862b52324e7e7a30e73966cd9b4762ab932cfe0716441935e38d308da6bced`. The [comparison report](../artifacts/audits/new-retina-intake-20261224/d4-comparison.json) includes the confusion matrix and both checkpoint hashes. The console log and validation reports are retained. Test inference remains unperformed.

Keep D3 B as the current comparison baseline. Before investing in longer runs, use a prespecified matched multi-epoch comparison with grade-specific recall guardrails or investigate label and source effects. An external patient-independent evaluation and clinical review remain necessary for any clinical claim.
