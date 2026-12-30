# Retina project journey

Living research log. Last reviewed 2026-12-20. This document preserves decisions and evidence across experiments. Detailed runbooks and machine-readable artifacts remain the source of truth for individual runs.

## Purpose and boundaries

Build a portfolio research prototype for diabetic retinopathy grading from retinal fundus photographs. The current target is five grades, 0 through 4. The initial idea was a web experience explaining the workflow and a mobile demo for research inference. Accuracy above 90% is a goal. It has not been demonstrated. Retinal DR grading does not establish whether someone has diabetes. This project is not a clinical screening or diagnostic device.

## Chronology

### Initial APTOS exploration

- Started with APTOS EDA and binary screening, grouping grades 0–1 versus 2–4. APTOS has 3,662 labeled competition training images and 1,928 unlabeled competition images.
- Created seed-42 splits, grouped detected duplicate candidates, and excluded six exact-duplicate groups with conflicting binary labels. The cleaned split had 2,556 train, 548 validation and 545 test images.
- A pretrained ResNet-18 binary run selected epoch 9. Internal test accuracy was 94.68%, sensitivity 94.55%, specificity 94.77% and AUROC 0.9865. The confusion counts were TP 208, TN 308, FP 17 and FN 12.
- This was binary grading on an internal split, with no reliable patient IDs. It cannot be compared directly with five-grade accuracy or treated as clinical validation.

### EyePACS and combining sources

- EyePACS was added as a separate source with patient grouping where available. A 10% training development run reported validation accuracy 73.62%, AUROC 0.6937 and sensitivity 51.07%. Its held-out test was skipped.
- The raw inventory counted 388,134 images, including copies and unverified sources. The candidate count was not a count of independent labeled patients.
- Early full-data attempts encountered CPU-only PyTorch, missing packages, PowerShell execution policy restrictions, occupied output folders and Windows restarts. The GPU environment was eventually verified with a GTX 1650.
- Benchmarks showed batch size 16 with two workers at roughly 64 images/s on the earlier 256,126-row pipeline. Storage and CPU decoding affected throughput. These estimates were short benchmarks and do not establish model quality.
- The 50,184-image combined five-grade ResNet-18 baseline recorded validation accuracy 72.3%, QWK 0.8186 and macro F1 0.5748. Internal test accuracy was 70.4%, QWK 0.8024 and macro F1 0.5538. See [baseline review](COMBINED_BASELINE_REVIEW_20261215.md).

### Provenance and data integrity

- Audited source metadata, grade mappings, duplicate lineage and patient identifiers. The selected candidate table contained 265,342 rows. The provenance audit verified 66,162 and quarantined 199,180.
- The verified grade counts before quality exclusions were 44,231 / 5,652 / 11,026 / 2,479 / 2,774 for grades 0–4. MMRDR CFP contributed verified rows. Many augmented and unified archive rows remained ambiguous.
- Source identifiers `archive_augmented_resized_V2` and `archive_dr_unified_v2` refer to folders under Downloads/Diabetes/archive. Keep originals; use manifest exclusions for uncertain rows.
- The first perceptual-hash union approach chained 66,102 images into a giant group. The retry used stricter candidates and pixel verification. Of 31,987 candidate pairs, 4,510 were verified and 27,477 rejected. The largest group was 10 images. Some patient identities remain unknown.
- Four nearly black images were excluded during quality preparation. The final Phase 6 split contains 52,927 train, 6,616 validation and 6,615 test images. Standardized 512px files and manifests were checksum verified.
- Evidence lives under `artifacts/audits/retina-provenance-20261216`, `retina-phase2-retry-phash-20261216`, `retina-phase3-20261216`, `retina-phase5-20261217` and `retina-phase6-20261217`. See [provenance audit](RETINA_PROVENANCE_AUDIT.md).

### Sanity run and Kaggle migration

- The one-epoch Phase 4 sanity run reached QWK 0.6523. Mild recall was 17.88%; severe grade was overpredicted. The data loader benchmark was approximately 377 images/s on the local setup.
- Reduced class weighting to inverse square root frequency, added ordinal loss to cross-entropy and saved resumable checkpoints. Kaggle T4 x2 provided remote compute. FP16 training and FP32 validation were used.
- Windows restarts and Kaggle interruptions motivated periodic checkpoints and short sessions. Checkpoints preserve optimizer and progress. Notebook completion can mean a planned pause.
- A Kaggle checkpoint source was rejected and a later push returned HTTP 409. Private checkpoint datasets and new notebook IDs resolved the launches. Preserve saved checkpoint pairs and runner signatures when resuming.

### Experiments A and B

| Experiment | Status at review | Best validation accuracy | QWK | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| A, random custom CNN, 384px | Early stopped at 22 epochs | 71.90% | 0.6664 | 47.64% |
| B, random custom CNN, 512px | Paused after 11 epochs in session 5 | 70.92% | 0.6554 | 46.24% |

- A's best checkpoint was epoch 15. B's saved session 5 checkpoint had 31,648 images processed in the next epoch. Later status must be checked before resuming.
- A/B session outputs were downloaded into `%LOCALAPPDATA%/RetinaBench/session5-results`. The held-out test was not evaluated for these runs.
- Notebooks: [A](https://www.kaggle.com/code/mathwithmatt/retina-cnn-a-384-session-5), [B](https://www.kaggle.com/code/mathwithmatt/retina-cnn-b-512-session-5).

### Experiment C

- Trained a custom CNN encoder with contrastive self-supervision for two epochs on the 52,927 verified training images. Fine-tuned on the five-grade labels.
- The initial 45-minute session limit caused frequent planned pauses. Changed the resume command to six-hour sessions. The PowerShell launcher `scripts/resume_c.ps1` prevents duplicate processes.
- At epoch 10, best saved validation QWK was 0.5973, accuracy 70.13% and macro F1 46.02%. Epoch 9 had 71.28% accuracy. Selection uses QWK, so the selected checkpoint may have lower accuracy.
- C's current status must be checked before resuming. Original files are under `%LOCALAPPDATA%/RetinaBench/ssl-finetune-trial-4`. See [resume instructions](RETINA_RESUME_AND_SSL.md).

### Experiment D

- The deadline prompted a move to transfer learning. Prepared ImageNet-pretrained EfficientNet-B0 with a new five-grade head, 384px inputs, batch size 4, AdamW, ordinal objective, validation QWK selection and resumable six-hour sessions.
- Start or resume with `scripts/run_retina_d.ps1`. Syntax checks passed. At the time of this review no completed D validation result was found locally. GPU training quality remains unverified.
- See [D runbook](RETINA_EXPERIMENT_D.md). A pretrained ResNet-50 was proposed as a possible second candidate, with no run recorded here.

## Data acquisition decisions

Prioritize independently verified examples of grades 1, 3 and 4. DDR, DeepDRiD, IDRiD and MESSIDOR-2 are candidate sources. Check original licenses, grade conventions and image IDs. MESSIDOR-2 adjudicated labels are distributed separately from images. Audit against existing sources before adding rows. Keep independent external evaluation data reserved where possible.

Unlabeled or ambiguous images remain in quarantine. They can enter a future self-supervised training pool after duplicate, patient overlap and quality checks. No model-generated label becomes expert ground truth automatically.

## Next decisions and risks

1. Complete or pause active jobs safely and record exact checkpoint versions.
2. Compare D with A/B/C on the same validation split using accuracy, QWK, macro F1, per-grade recall and confusion matrices.
3. Inspect severe/proliferative false negatives and source-specific performance with qualified graders where available.
4. Freeze the chosen model and evaluation protocol. Check prior test use before selecting an independent external cohort. The earlier Phase 5 run already reported an internal test result.
5. Present the demo as a research prototype with limitations and ungradable-image handling. No accuracy guarantee or clinical readiness has been established.

## Update protocol

Append dated entries for each material decision, failed attempt, fix and completed experiment. Record the run ID, data manifest hash, configuration, checkpoint location, validation metrics, stopping reason and test exposure. Label unverified observations and preserve previous results. Link logs and runbooks instead of copying patient data or credentials. Record the final outcome and limitations when the project ends.

## 2026-12-20 · D progress review

EfficientNet-B0 is running locally at 384px with batch 4. Epoch 1 validation accuracy was 74.86%, QWK 0.7618 and macro F1 0.5480. Epoch 2 reached 77.04% accuracy, QWK 0.7537 and macro F1 0.5520. The saved best-QWK checkpoint currently points to epoch 1. Two epochs do not establish final accuracy. The first two epochs took approximately four hours including startup and validation. At this pace the full 20-epoch budget is roughly 40 hours, with early stopping and six-hour session pauses possible. No held-out test evaluation has been run for D. Results are in `%LOCALAPPDATA%/RetinaBench/efficientnet-b0-d`.

### 2026-12-20 · D tactical review

D completed four epochs and paused at 1,504 images into epoch 5. Epoch 3 was selected by QWK with 79.47% validation accuracy, QWK 0.7794 and macro F1 0.5866. Epoch 4 reached 78.19% accuracy and QWK 0.7611. Grade 1 recall was 27.61%, grade 3 recall 31.05% and grade 4 recall 62.09% on the selected checkpoint. More training data must pass provenance and overlap checks. Proposed next steps are a controlled lower-learning-rate fine-tune, source-specific error analysis and targeted acquisition of verified minority-grade images. These changes have not yet been tested.

### 2026-12-20 · Deadline contingency plan

Prepared [the decision plan](RETINA_DEADLINE_DECISION_PLAN.md) with compute budgets, continuation gates, data intake checks and fallback experiments. Added `scripts/retina_run_review.py` to summarize saved histories without accessing test data. The script was checked against D's history. No new training was launched.

### 2026-12-21 · DeepDRiD training mix

Prepared a separate [DeepDRiD mix trial](RETINA_DEEPDRID_MIX_RUNBOOK.md). Eye-level labels were joined to regular training views by laterality. Of 1,200 views, 631 were excluded for quality or grade and 203 for potential overlap. The remaining 366 were added to training only, with grade counts 126 / 46 / 78 / 84 / 32. The original 66,158 rows and evaluation splits were verified unchanged. Hash screening is heuristic and patient overlap cannot be ruled out. The local mix is under `%LOCALAPPDATA%/RetinaBench/deepdrid-mix-1`. DDR remains incomplete and excluded. No new model training or held-out testing was launched. The new PowerShell launcher passed syntax validation.

## 2026-12-21 · Incoming download inspection

- The DDR download directory contains parts .001 through .006, each 1,572,864,000 bytes. The bundled DDR README describes ten chunks. A read-only ZIP parser could not find a usable central directory when reading the six parts together. Download the missing parts or obtain a complete matching release before extraction.
- The C: drive had approximately 7.49 GB free during inspection. The six existing parts alone total approximately 9.44 GB in decimal units. A joined archive and extracted files require additional space.
- DeepDRiD is already extracted. Its regular training folder contains 1,200 JPG files and a CSV with patient, image, eye-level and patient-level fields. The download also contains validation and ultra-widefield data. The eye-level label mapping still needs verification before inclusion.
- No source files were removed or modified. DDR licensing in the local README is CC BY-NC-SA 4.0. Review intended use before app integration. No new training or test evaluation was launched.

### 2026-12-21 · DDR archive recovery

All ten parts are now present. A read-only ZIP directory inspection succeeded. Full extraction requires 14.10 GiB and C: had about 5.03 GiB free. The grading subset alone requires 13.21 GiB. Extracted the three grading label files with CRC verification to `Downloads/Diabetes/DDR-labels-only`. Full image extraction remains pending sufficient free space. The new `scripts/extract_ddr_parts.py` reads the parts directly without a joined copy and checks available space before writing. All original parts remain intact. No training or test evaluation was launched.

At the user's request to use C:, extracted a bounded 1 GiB random sample of DDR training images to `Downloads/Diabetes/DDR-train-sample-1GiB`. The sample contains 1,084 images with matching labels, grades 0–4 respectively 576 / 51 / 378 / 19 / 60. ZIP CRC checks completed. Available space fluctuated during inspection, so the extractor retained a 2 GiB free-space reserve. The full archive remains unextracted and original parts remain intact. The sample has not been audited for overlap or used in training.

### DDR full extraction follow-up

C: now has 23.96 GiB free, sufficient for the 14.10 GiB extracted files. The current archive directory is missing part .009. A search of Downloads, the project and the Recycle Bin did not locate it. The extractor refused to start. Restore the matching part before retrying. No existing files were changed and no full extraction was performed.

### DDR full extraction completed

The matching .009 part returned. All ten parts were read directly into `Downloads/Diabetes/DDR-extracted-full/DDR-dataset`. Extraction completed with ZIP CRC checks for all 18,218 files. The grading train, validation and test label files are present. Approximately 6.2 GiB remained on C: immediately after extraction. Original archives and the earlier sample were preserved. DDR has not yet been added to the training manifest or evaluated.

### D1 · DDR intake and fine-tuning preparation

Prepared [D1](RETINA_D1_RUNBOOK.md) using the original verified mix, DeepDRiD and screened DDR training views. Of 6,835 DDR training images, 3,383 were added. The audit excluded 575 ungradable/unknown grades, 18 exact duplicates and 2,859 possible overlap candidates. The resulting split is 56,676 / 6,616 / 6,615. Original evaluation rows remain unchanged. DDR validation/test were excluded. The pHash screen is heuristic and cannot establish patient independence.

D1 initializes from a frozen copy of D's epoch 3 checkpoint in `%LOCALAPPDATA%/RetinaBench/d1-data/init_d_qwk.pt`. It uses differential learning rates and saves to `%LOCALAPPDATA%/RetinaBench/efficientnet-d1`. The manifest loaded successfully and the checkpoint matched the architecture on CPU. The PowerShell launcher is `scripts/run_retina_d1.ps1`. No D1 GPU training or held-out evaluation has been launched.

### 2026-12-22 · D1 validation review cadence

The user reaffirmed the goal of at least 90% accuracy and requested review every one or two epochs. At inspection, D1 was running with `latest.pt` at epoch index 0 and 50,000 examples processed. No completed validation history was present, so no D1 accuracy was available. The trainer already validates every epoch and selects `best_qwk.pt` by validation QWK. Added `scripts/watch_retina_d1.py` for read-only reviews in percentages every one or two completed epochs. It does not pause or change training. See the D1 runbook for commands. The active runner and checkpoint signature were left unchanged. No held-out test evaluation was performed. The 90% target remains unverified.

### 2026-12-23 · D1 three-epoch review

The saved D1 history showed validation accuracy 78.88%, 80.56%, 77.89% and QWK 0.8080, 0.8152, 0.8134 for epochs 1–3. The best-QWK checkpoint at inspection was epoch 2, with macro F1 63.28%. Grade 1, 3 and 4 recall were 37.35%, 47.18% and 67.87%. The run remained active. Evidence is in `%LOCALAPPDATA%/RetinaBench/efficientnet-d1/history.json` and `best_validation.json`, with checkpoints in the same directory. No held-out test evaluation was performed.

D1 already fine-tunes ImageNet-pretrained EfficientNet-B0 from D's checkpoint with differential learning rates and warmup. Proposed reviewing epochs 4–5, then comparing a controlled lower-rate continuation or objective ablation if progress stalls. An alternative pretrained backbone is a subsequent comparison. No new trial was launched and the 90% goal remains unmet. See the D1 runbook.

### 2026-12-23 · Concurrent D2 trial

D1 was active on the GTX 1650 at approximately 93% GPU utilization and 891 MiB of 4 GiB used. Prepared and launched a separate one-epoch D2 continuation alongside it. D2 froze D1 epoch 2 in `%LOCALAPPDATA%/RetinaBench/d2-init/best_qwk.pt` with SHA-256 `10e13c1b5d1a15ea6cdc72770c339fce7efbe5d22734398086fbeb032ce4bf4a`. The frozen validation accuracy was 80.56% and QWK 0.8152. D2 uses a lower learning rate and a fresh optimizer. The existing warmup spans two epochs, so this short trial uses only its first half.

At follow-up both training processes were present, GPU utilization was 100% and reported memory was 1,624 MiB. D2 passed its backend probe and entered training. Logs are in `%LOCALAPPDATA%/RetinaBench/logs/d2-20261222-215923.*.log` and D2 checkpoints/results go to `%LOCALAPPDATA%/RetinaBench/efficientnet-d2-low-lr`. No completed D2 validation result was available at inspection. No held-out test was evaluated. See [D2 runbook](RETINA_D2_RUNBOOK.md). Concurrent execution may slow both runs. The comparison includes additional training and does not isolate learning rate.

### 2026-12-23 · D2 checkpoint write recovery

The D2 write failed with an `iostream stream error` at approximately 33,600 images. The previous `latest.pt` loaded successfully on CPU at 32,000 images. C: had approximately 2.65 GiB available during inspection. The cause of the write failure is unconfirmed. Restarted D2 from the readable checkpoint and verified the log reported `seen=32,000`. D1 was still running. Retry logs are in `%LOCALAPPDATA%/RetinaBench/logs/d2-retry-20261222-232113.*.log`. No test evaluation was performed. A recurrence requires checking storage and filesystem health.

### 2026-12-23 · Stop and hand off D2

Stopped both trainers for the user to run D2 in PowerShell. Checkpoints were verified readable on CPU afterward. D1 saved four completed epochs and 12,000 images of epoch 5. D2 saved 52,000 of 56,676 images in epoch 1. Unsaved progress after the last checkpoint was discarded. Checkpoints remain in the respective `%LOCALAPPDATA%/RetinaBench/efficientnet-d1` and `efficientnet-d2-low-lr` folders.

D1 validation accuracy for epochs 1–4 was 78.88%, 80.56%, 77.89%, 79.07%. Epoch 4 had the best QWK of 0.8181 and macro F1 of 63.56%. Training loss decreased from 0.9705 to 0.8299, while validation accuracy fluctuated. A final accuracy forecast is not reliable from four epochs. D2 validation remains unmeasured. No held-out test evaluation was performed. See the D2 runbook for the resume command.

### 2026-12-23 · D2 launcher guard fix

The D2 launcher incorrectly detected the read-only watcher as a trainer because both command lines contain the D2 output path. No D2 trainer was active at inspection. Updated the guard to require the training script and D2 path together. The saved checkpoint remained at 52,000 images. The user can rerun the launcher while the watcher stays open. No training or test evaluation was launched during this fix.

### 2026-12-23 · D2 results and next decision

D2 completed one epoch with 79.75% validation accuracy, QWK 0.8232 and macro F1 64.00%. The frozen D1 epoch-2 initialization had 80.56% accuracy, QWK 0.8152 and macro F1 63.28%. D2 grade recalls were 91.54%, 46.55%, 56.66%, 54.44% and 73.65%. Evidence is in `%LOCALAPPDATA%/RetinaBench/efficientnet-d2-low-lr/history.json`, `best_validation.json` and `status.json`. The best checkpoint SHA-256 is `f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f`. The test split was not evaluated.

Training grade counts were verified from the D1 manifest as 37,102 / 4,745 / 10,172 / 2,140 / 2,517. The proposed D3 decision plan in `docs/RETINA_D3_DECISION_PLAN.md` prioritizes provenance and overlap checks, matched loss comparisons, then resolution and backbone trials. Candidate dataset access and limitations are recorded there. No D3 training or new data intake was launched.

### 2026-12-23 · D3 experiment tooling prepared

Prepared the [D3 PowerShell runbook](RETINA_D3_RUNBOOK.md), a resumable trainer, a sequential launcher and a review command. The loss stage compares a matched weighted ordinal control, an unweighted ordinal objective and plain cross-entropy. Resolution compares 384 and 512 with the same initialization and loss. The backbone stage compares fresh ImageNet-initialized EfficientNet-B0 and ConvNeXt-Tiny with matched training settings. No real D3 training or held-out test evaluation was launched.

The live preflight passed on the GTX 1650 with 56,676 train and 6,616 validation images. A synthetic GPU forward/backward and optimizer step passed for B0 at 384 and 512 and ConvNeXt at 384, using microbatch 2 and FP16. ConvNeXt's smoke test used random weights to avoid downloading the pretrained file. A synthetic CPU training/resume test passed. Actual convergence and multi-epoch GPU runtime remain unverified. D1 and D2 checkpoints were preserved.

### 2026-12-23 · D3 results and new folder audit

D3 one-epoch validation results were Control 77.37% accuracy / 0.7983 QWK / 61.36% macro F1, A 80.58% / 0.8060 / 61.97%, and B 80.55% / 0.8072 / 62.42%. A and B favored grade 0 recall above 93%, while grade 3 recall was 37.10% and 35.89%. R384 repeated B's recipe and scored 80.55%. R512 was still running at inspection, with no completed validation history. Results are in the respective `%LOCALAPPDATA%/RetinaBench/d3-*-e1-m2-seed42` folders. No test scoring was performed.

The recent `archive` and `archive1` folders contain identical Messidor-2 grading CSVs and no fundus image files. The CSV has 1,017 / 270 / 347 / 75 / 35 gradable images for grades 0–4 and four ungradable rows. A filename-stem search across Downloads/Diabetes found no matching images. `FGADR-gh-pages` contains repository documentation and illustrations, not the dataset images. These checks do not exclude renamed copies elsewhere. Obtain the authorized image files and verify overlap and license before adding data. No dataset or training manifest was modified.

### 2026-12-23 · Dataset possession review

Compared the supplied dataset list with the local Downloads/Diabetes tree, D1 manifest and provenance documentation. EyePACS, APTOS, DDR, DeepDRiD and MMRDR-CFP are confirmed locally and have screened D1 rows. Messidor-2 has duplicate label CSVs without confirmed matching images, and the FGADR folder contains documentation only. A complete IDRiD release was not confirmed. Other named releases were not identified in the inspected tree. Anonymous mixed folders retain provenance uncertainty. See `docs/DATASET_POSSESSION_REVIEW.md`. No files were changed or added to training.

### 2026-12-24 · Storage audit

Measured local folder sizes and compared redundant files without deleting or moving anything. All 3,662 renamed Moredataset2 images matched APTOS originals by SHA-256 and had separate file identities. All 1,084 DDR sample images matched the extracted DDR files by SHA-256 and had separate file identities. The historical Moredataset2 audit recorded 62 conflicting original duplicate labels. The 32 Kaggle image ZIPs contained 66,158 images whose SHA-256 hashes matched the D1 cache and manifests. The DDR archive remains an optional backup after its previously CRC-verified extraction.

Sampled D1, DeepDRiD-mix and SSL cache images share physical file identities through hardlinks. Deleting one linked cache alone may free almost no image storage. The [storage audit](STORAGE_AUDIT.md) records recommended candidates, preservation requirements and limitations. C: had approximately 4.21 GiB free at the end of inspection.

### 2026-12-24 · New dataset intake review

The new local audit found 2,777 distinct, single-label FDR26 candidates after excluding 62 conflicting hash groups and collapsing identical files. Their provisional grade counts are 485 / 630 / 515 / 592 / 555. One image and one metadata ID did not join. The metadata matches the published v3 MD5, while the extracted images have not been authenticated against the official archive. The source uses ALFEDIAM and needs a verified grading crosswalk and patient grouping.

BMRD's 896 DR files with level folders use a four-level scheme and contain 45 conflicting-level hash groups. SRahim has 589 distinct provisionally mapped, single-label candidates, with academic-use restrictions to review. The multi-class ZIP appears to contain augmented images. MAPLES and Retinal-Lesions derive from existing sources. Details and reproduction instructions are in [the intake review](RETINA_NEW_DATA_INTAKE.md) and [audit evidence](../artifacts/audits/new-retina-intake-20261224/summary-v2.json).

D3 R512 finished at 80.86% validation accuracy, 0.8047 QWK and 60.61% macro F1. R384 scored 80.55%, 0.8072 and 62.42% respectively. The small accuracy increase does not establish improvement across grades. No new data was added to a training manifest, no training was launched, and the held-out test was not scored. The 90% target remains unverified.

### 2026-12-24 · FDR26 verification and D4 research intake

Downloaded the official FDR26 ZIP, verified its published MD5 and compared all 3,000 local image SHA-256 hashes with the archive. The metadata checksum and numeric/name grade agreement passed. The verified ZIP is retained at `%LOCALAPPDATA%/RetinaBench/source_archives/Fundus_FDR26_zenodo_v3.zip`.

Of 2,999 exact metadata joins, 62 conflicting hash groups were excluded and 98 nonconflicting duplicate extras collapsed. Conservative orientation-aware pHash screening flagged 431 possible D1 overlaps and 606 possible within-FDR matches. These are candidates, not confirmed duplicates. The resulting 1,740 research candidates (grades 0–4: 302 / 371 / 301 / 378 / 388) were standardized for training only. D4 contains 58,416 train, 6,616 validation and 6,615 test rows. All 71,647 cache hashes passed validation and all 69,907 D1 row fields remain unchanged. The held-out test has not been scored.

FDR26 lacks a verified patient identifier and its ALFEDIAM-to-ICDR mapping remains provisional. BMRD lacks a defensible five-grade mapping and has conflicting hashes. All 600 SRahim files matched upstream Git blobs, but academic-use terms and full overlap need review. These sources were excluded from D4. Evidence and commands are in the [D4 runbook](RETINA_D4_INTAKE_RUNBOOK.md) and [audit report](../artifacts/audits/new-retina-intake-20261224/d4-validation.json).

The D4 preflight passed on the GTX 1650. A one-epoch D4 comparison using the D3 B recipe was launched. Results will be recorded separately when complete. No final test evaluation was run.

### 2026-12-24 · D4 one-epoch comparison completed

D4 scored 80.83% validation accuracy, 0.8084 QWK and 61.69% macro F1, compared with D3 B at 80.55%, 0.8072 and 62.42%. Grade 1 recall decreased from 43.01% to 39.82% and grade 3 from 35.89% to 30.24%. Grade 4 increased from 70.40% to 72.56%. The small accuracy gain and lower macro F1 do not establish an overall improvement. The same runner, initialization, seed, architecture, loss and batch settings were confirmed in checkpoint signatures. D4 has additional optimizer steps.

The completed checkpoint is `%LOCALAPPDATA%/RetinaBench/d4-fdr-b-e1-m2-seed42/best_qwk.pt`, SHA-256 `53862b52324e7e7a30e73966cd9b4762ab932cfe0716441935e38d308da6bced`. See [comparison evidence](../artifacts/audits/new-retina-intake-20261224/d4-comparison.json) and the [D4 runbook](RETINA_D4_INTAKE_RUNBOOK.md). No test inference occurred. Retain D3 B as the baseline pending a matched longer comparison and clinical review of the provisional label mapping.

### 2026-12-24 · D5 label audit and domain analysis

Two frozen D3 models scored the 1,740 screened FDR26 candidates without FDR training. Their average logits agreed with source grades 31.61% of the time. A confidence-and-margin rule flagged 705 disagreements for review, not confirmed errors. A grade-matched domain classifier on 1,000 images produced cross-validated AUC 0.9945 and balanced accuracy 96.3%. This indicates strong sample appearance differences and does not establish the correctness of labels.

The indexed D1 training portion contained 52,927 distinct raw hashes with no conflicting exact-byte labels. Another 3,749 DDR and DeepDRiD rows were outside this raw index. A blinded local review interface was tested with synthetic records. Its sample contains 705 flags and 100 random controls. No medical labels were edited.

The D3 A/B ensemble with a small calibration grid reached 81.02% accuracy on a group-separated validation check, compared with 80.86% for D3 B. Macro F1 fell from 63.29% to 62.96%. The accuracy-difference bootstrap interval was -0.31 to +0.66 percentage points. The check partition was previously exposed during checkpoint selection. A secondary grade >=2 experiment reached 84.01% accuracy, 89.33% sensitivity and 82.27% specificity. This is not clinical screening validation.

A one-epoch D5 WCE trial was launched on D1 with quarter-power class weights and the frozen D2 initialization. FDR26 was excluded from this trial. The held-out test remains unscored. See the [D5 runbook](RETINA_D5_LABEL_AUDIT_RUNBOOK.md) for evidence and limitations.

### 2026-12-25 · D5 and D6 completed

D5 WCE finished at 79.08% validation accuracy, 0.8031 QWK and 61.70% macro F1. Grade 1 and 3 recall rose to 46.37% and 39.92%. The process stopped at 52,000 images and resumed from the saved optimizer checkpoint. Its best checkpoint is `%LOCALAPPDATA%/RetinaBench/d5-wce-e1-m2-seed42/best_qwk.pt`, SHA-256 `1d250dd62313089419acff5d3ff01ffca7ea17afcebf660740846b732d5d925e`.

D6 source-family-weighted CE finished at 80.55% accuracy, 0.8064 QWK and 62.58% macro F1. Grade 1 and 3 recalls matched D3 B at 43.01% and 35.89%. Its best checkpoint is `%LOCALAPPDATA%/RetinaBench/d6-swce-e1-m2-seed42/best_qwk.pt`, SHA-256 `4eee49b05c8d8c15f7c40ab49ce65217876cdf492cb71219cf814d1acb644e35`. Both trials used one seed and reused validation.

Fixed color normalization changed D3 B accuracy from 80.86% to 80.59% on the validation check and from 31.49% to 31.95% on screened FDR images. The transform was not adopted. D3 B remains the baseline. No original labels were changed and no held-out test inference occurred. [D5/D6 runbook](RETINA_D5_LABEL_AUDIT_RUNBOOK.md) links the reports and blinded review workflow.

### 2026-12-24 · Progress and problem review

Reviewed the Plan ML project phases chat, saved D1–D5 histories and the D5 audit. D2's best-QWK checkpoint scored 79.75% validation accuracy, 0.8232 QWK and 64.00% macro F1. D3 B scored 80.55% / 0.8072 / 62.42%; R512 scored 80.86% / 0.8047 / 60.61%. D4 scored 80.83% / 0.8084 / 61.69%, with grade 3 recall 30.24%. These runs use different budgets and initializations, so comparisons need qualification.

The main gaps are weak grade 1 and 3 recall, uneven grade counts, and uncertain transfer to new sources. FDR26 agreement of 31.61% with the frozen D3 ensemble is not a label accuracy estimate. The domain classifier AUC of 0.9945 describes separability in the sampled images. D5 weighted-loss status was still running with no saved validation result at review. No training or test inference was launched for this review. The D-series held-out test remains unscored in the saved records. Evidence is in [D5](RETINA_D5_LABEL_AUDIT_RUNBOOK.md), [D3](RETINA_D3_RUNBOOK.md) and [D4](RETINA_D4_INTAKE_RUNBOOK.md).

### 2026-12-25 · Binary target migration and D5 baseline

The release specification narrows the research endpoint to grades 0–1 versus 2–4. The former five-grade D5/D6 runs remain preserved. This is a severity-group experiment and cannot establish a healthy eye or diagnose diabetes. See [ADR 001](ADR-001-BINARY-TARGET.md).

Prepared binary-v2 from the reviewed D1 manifest. Train contains 41,847 lower-severity and 14,829 moderate-or-worse images; development contains 4,988 and 1,628. The 6,615 internal test rows remain locked. The manifest and train/development cache checks passed. Known groups do not cross splits. Unknown patient IDs and 3,749 train-only additions without Phase 2 group joins remain limitations. No new source labels were inferred. [Data audit](DATA_AUDIT_REPORT.md) and [manifest evidence](../artifacts/audits/binary-release-20261225/manifest_record.json) record the scope.

D5/B0 aggregated the frozen D2 five-grade softmax outputs on reused development data at threshold 0.5. It scored 91.49% accuracy, 75.98% sensitivity, 96.55% specificity and 0.9459 ROC-AUC. It missed 391 positives, particularly grade 2. The 90% accuracy goal is therefore insufficient by itself. The checkpoint SHA-256 is `f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f`. [Evaluation report](EVALUATION_REPORT.md) links metrics, calibration and bootstrap evidence. Predictions remain in the private local D5 output folder.

The GTX 1650 FP16/cuDNN probe produced NaNs. FP32 with cuDNN passed a bounded forward/backward, checkpoint round trip and metric test. CPU synthetic pause/resume tests passed. A disposable 64-image per-stage benchmark measured approximately 8.4 images/sec and 182 MiB peak allocated for fine-tuning, suggesting roughly 1.88 hours per training epoch before validation and checkpoint I/O. [Benchmark](../artifacts/audits/binary-release-20261225/benchmark.json) records the short probe. D6/B1 is prepared with a frozen-head stage followed by final-block fine-tuning. Full D6 training was not started. No held-out test inference occurred. [Runbook](BINARY_TRAINING_RUNBOOK.md) and [readiness report](D6_TRAINING_READINESS.md) contain the commands and remaining gates.

### 2026-12-25 · Binary D6 completed and evaluated

D6 stopped after four epochs with patience 3. The best ROC-AUC checkpoint was epoch 1, when only the new head was trained. Subsequent final-block fine-tuning did not improve the selection metric. The checkpoint is `%LOCALAPPDATA%/RetinaBench/binary-d6-b1-e6-h1-m4-a4-p3-seed42/best_auc.pt`, SHA-256 `996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`.

At 0.5, D6 scored 91.67% accuracy, 78.69% sensitivity, 95.91% specificity and 0.9563 ROC-AUC on reused development data. Relative to D5, it missed 44 fewer positives and generated 32 more false positives. The paired 95% group-bootstrap interval for accuracy difference was −0.32 to +0.73 percentage points. Grade 1 negative-group correctness fell by 10.27 points. EyePACS sensitivity also fell. See the [evaluation report](EVALUATION_REPORT.md) and [paired evidence](../artifacts/audits/binary-release-20261225/d6-paired-comparison.json).

An exploratory same-partition threshold of 0.162 yielded 90.05% sensitivity, 88.53% specificity and 88.91% accuracy. This is a tradeoff estimate, with no threshold frozen. No further training or test inference was performed during this review. Unknown patient links, repeated development selection and absent independent evaluation remain limitations.

### 2026-12-25 · Threshold, ensemble and flip experiments

Recomputed original D5/D6 development predictions and horizontal flips. A deterministic group split yielded 3,342 calibration and 3,274 check rows. Both were previously exposed during selection. D6 at 0.5 scored 91.51% check accuracy, 78.95% sensitivity and 96.25% specificity. The D5/D6 ensemble with TTA reached 91.84%, 78.06% and 97.05%. Its paired accuracy-difference interval was −0.30 to +0.89 percentage points. Accuracy-tuned thresholds did not improve their corresponding check baselines. The simpler D6 remains provisional.

Grade 2 accounted for 315 of 347 D6 false negatives, and grade 1 for 126 of 204 false positives. Original size headers were available for 6,241 images. Quality and resolution signals are confounded by source and grade. The [runbook](BINARY_D7_RUNBOOK.md) and [aggregate evidence](../artifacts/audits/binary-release-20261225/cheap-experiments-report.json) contain the comparisons.

Prepared a separate D7 trial changing only BCE positive weighting to the capped square root of the training class ratio, 1.6799. GPU preflight, bounded 32-image integration and synthetic resume tests passed. Temporary integration checkpoints were removed. No full D7 training or test inference was launched. The planned checkpoint is `%LOCALAPPDATA%/RetinaBench/binary-d7-weighted-e2-h1-m4-a4-p3-seed42/best_auc.pt` for the two-epoch trial.

### 2026-12-26 · D7 evaluation and D8/D9 preparation

D7 completed two epochs. The selected epoch 1 scored 91.35% accuracy, 82.62% sensitivity, 94.21% specificity and 0.95636 ROC-AUC on reused development data. D6 scored 91.67%, 78.69%, 95.91% and 0.95631 respectively. D7 reduced false negatives from 347 to 283 while increasing false positives from 204 to 289. Its best checkpoint is `%LOCALAPPDATA%/RetinaBench/binary-d7-weighted-e2-h1-m4-a4-p3-seed42/best_auc.pt`, SHA-256 `1f8f3d21ebedba59ea9c725ac34c0fb2e41506827aa0ddef169edf775257d3b0`. The second epoch did not improve AUC.

The matched D8 pilot trained the same initialized head on 4,096 distinct rows per arm. Doubling the sampling priority of grades 1 and 2 raised fixed-threshold pilot accuracy from 89.65% to 90.51% and sensitivity from 64.13% to 68.92%. After calibration, the exploratory check accuracy difference was only about 0.09 percentage points. These smaller pilots cannot establish superiority over the full D6 run. Evidence is in [D7 comparison](../artifacts/audits/binary-release-20261226/d6-d7-comparison.json) and [D8 pilot comparison](../artifacts/audits/binary-release-20261226/d8-pilot-comparison.json).

Prepared a full-size D8 head-only trial with replacement and resumable optimizer state. D9 is a local-only frozen DINOv3 probe. No authorized DINOv3 snapshot or Transformers installation was present; the model is gated and a real-model integration check remains pending. The probe's synthetic interface tests passed. The [D8/D9 runbook](BINARY_D8_D9_RUNBOOK.md) records commands and limitations. The held-out test was not evaluated.

### 2026-12-26 - Full D8 result and public DINO fallback

D8 completed one head-only epoch and development evaluation. It scored 91.63% accuracy, 82.00% sensitivity, 94.77% specificity and 0.95529 ROC-AUC. Compared with D6, it missed 54 fewer positives and generated 57 more false positives. The paired check accuracy interval spans zero. The 56,676 draws covered only 34,889 distinct training images because sampling was with replacement. This limits attribution to grade weighting. D6 remains provisional. [D8 metrics](../artifacts/audits/binary-release-20261226/d8-full-metrics.json) and [paired comparison](../artifacts/audits/binary-release-20261226/full-trial-comparison.json) contain the evidence. The D8 checkpoint is `%LOCALAPPDATA%/RetinaBench/binary-d8-boundary-full-e1-v1/head.pt`, SHA-256 `11c1233c4229487345b759a7485d0ede4481241980da5351ac36f6e516c6f223`.

DINOv3 required gated access and no authorized snapshot was available. As a separate fallback, downloaded the public [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. The model weight checksum matched the repository metadata. Dependencies were installed in an isolated local directory. The frozen-feature GPU preflight passed with shape 4 by 384. D9b is being evaluated on a 4,096-row training sample and the reused development set. No test inference was performed. See the [runbook](BINARY_D8_D9_RUNBOOK.md).

### 2026-12-26 - D9b and ensemble results

D9b completed with 85.40% accuracy, 63.70% sensitivity, 92.48% specificity and 0.86621 ROC-AUC on reused development data. The same 4,096 training rows were selected for the uniform EfficientNet pilot. Different initialization and preprocessing limit causal attribution. DINOv3 remains untested. The D9b classifier is `%LOCALAPPDATA%/RetinaBench/binary-d9b-dino-pilot-v1/classifier.joblib` and the pinned encoder is under `%LOCALAPPDATA%/RetinaBench/models/dinov2-small-ed25f3a`. [Metrics](../artifacts/audits/binary-release-20261226/d9b-probe-metrics.json), [matched-size comparison](../artifacts/audits/binary-release-20261226/d9b-matched-size-comparison.json).

A D6/D8 equal-weight average scored 91.73% full-development accuracy versus 91.67% for D6. The exploratory paired check accuracy interval of -0.12 to +0.49 pp includes zero. Keep D6 as the provisional simpler candidate. [Ensemble evidence](../artifacts/audits/binary-release-20261226/d6-d7-d8-ensemble-comparison.json).

The DINOv2 processor defaults to a center crop. Started a D9c full-frame resize diagnostic using the same encoder, sample and classifier recipe. The test remains locked.

### 2026-12-26 - D9c full-frame diagnostic completed

D9c used the same DINOv2 snapshot and 4,096 training rows as D9b, with a full-frame resize in place of center cropping. It scored 84.49% accuracy, 61.36% sensitivity, 92.04% specificity and 0.85797 ROC-AUC. The default-crop D9b scored 85.40%, 63.70%, 92.48% and 0.86621. Neither probe matched the task-trained EfficientNet baseline. D9c's classifier is `%LOCALAPPDATA%/RetinaBench/binary-d9c-full-frame-v1/classifier.joblib`. [Metrics](../artifacts/audits/binary-release-20261226/d9c-probe-metrics.json), [comparison](../artifacts/audits/binary-release-20261226/d9c-trial-comparison.json).

D6 remains provisional. A bounded D10 global-plus-patch comparison is the next candidate if original resolution and source coverage support it. Standardized 512-pixel images cannot recover lost detail. Use a matched global-only control, image-level aggregation and group-separated development evaluation. No D10 training or held-out test inference was performed. All reported metrics reuse development data and cannot establish clinical performance.

### 2026-12-26 - D10 audit, resolution trial and MIL preparation

Audited native headers and D6 development errors by source and grade. Of 56,676 train and 6,616 development rows, 33,064 and 4,215 had headers at least 768 pixels on both axes. Another 3,146 and 375 headers were unavailable, 16,717 and 2,026 were smaller, and 3,749 train-only rows lacked lineage. Header size cannot prove optical detail. The initial lineage read included non-label metadata for locked-test entries in the combined Parquet. No locked-test images, labels or predictions were evaluated. The audit and planning scripts now filter lineage to train/development. [Native audit](../artifacts/audits/binary-d10-20261226/native-audit.json).

The [alternate audit](../artifacts/audits/binary-d10-20261226/alternate-source-candidates.json) found larger linked cropped candidates for 10,557 train and 1,293 development EyePACS rows. Their greater dimensions do not prove more detail. The first exploratory plan included derived sources, so it was preserved and a new direct-source plan was created. No images or labels were replaced. The primary plan contains 3,001 train and 1,200 development rows before native crop checks. It is dominated by MMRDR CFP and APTOS and has no EyePACS development rows. [Plan summary](../artifacts/audits/binary-d10-20261226/primary-plan-summary.json).

The bounded primary D10-A fine-tunes used 513 train and 255 development images, one epoch at each resolution, from the same D6 checkpoint. Full-development AUC was 0.9637 at 384 and 0.9532 at 512. On 130 check images, calibration-only thresholds gave grade 2 recall of 19/28 and 17/28, with specificity 93.10% and 96.55%. The paired recall difference interval was -17.40 to 0.00 pp. Descriptively matched 95.40% specificity gave 16/28 and 19/28, illustrating the instability of this small sample. The data do not establish a benefit from 512. [Metrics and checkpoint hashes](../artifacts/audits/binary-d10-20261226/resolution-metrics-primary.json), [paired comparison](../artifacts/audits/binary-d10-20261226/resolution-comparison-primary.json), [descriptive comparison](../artifacts/audits/binary-d10-20261226/resolution-matched-primary.json). Checkpoints are `%LOCALAPPDATA%/RetinaBench/d10a-primary-384-v2/latest.pt` and `d10a-primary-512-v2/latest.pt`.

The GTX 1650 primary benchmark measured 0.254 seconds per image for six frozen views and 71 MiB peak allocated, using 12 training images. The projected extraction time is about 18 minutes and 123 MiB for 4,201 rows. The batch-two fine-tune probe measured 115 and 168 MiB at 384 and 512. Short timings exclude several overheads. [Feature benchmark](../artifacts/audits/binary-d10-20261226/benchmark-primary.json), [resolution benchmark](../artifacts/audits/binary-d10-20261226/resolution-benchmark-primary.json), [cache verification](../artifacts/audits/binary-d10-20261226/cache-primary-verification.json).

Decision is GO for the bounded manual D10-B pilot and NO-GO for scaling or D10-C pending its results. No full MIL extraction or real-data head training was launched. The [D10 runbook](BINARY_D10_RUNBOOK.md) gives the PowerShell commands, promotion gates, limitations and recovery. Six synthetic tests passed. No locked-test inference occurred.

### 2026-12-26 - D10-B completed, scaling NO-GO

The manual D10-B pilot completed with all 3,001 training and 1,200 development rows retained. The development partition had 593 calibration and 607 check rows. At calibration-selected thresholds targeting 95% specificity, MIL detected 88/134 grade 2 cases versus 74/134 for the global 384 control. The paired grade 2 recall difference was +10.45 pp, with a 95% known-group interval of +4.41 to +16.92 pp. Check specificity fell from 97.01% to 95.52%, grade 1 false positives rose from 11/66 to 17/66, and ROC-AUC fell from 0.9700 to 0.9660. The specificity, grade 1 and AUC gates failed.

At descriptively matched 95.02% check specificity, global 384 detected 95/134 grade 2 cases, MIL 91/134, global 512 98/134 and D6 90/134. These descriptive thresholds used check labels and cannot be deployed. The calibrated-threshold gain did not establish a matched-specificity benefit. Keep D6 provisional and do not launch D10-C. The source-biased cohort, reused development and unknown patient links limit inference.

[Aggregate report](../artifacts/audits/binary-d10-20261226/pilot-primary-report.json) SHA-256 `26c54341459b70f001d987f911343164a4c312512fed43c25320d2a13d3ea454`; [final decision](../artifacts/audits/binary-d10-20261226/final-pilot-decision.json). Features remain in `%LOCALAPPDATA%/RetinaBench/d10-b-features-primary-v2` and heads in `d10-b-pilot-primary-v2/heads.pt`, SHA-256 `24979a273ce0793dbed12cc32c9bb65a2a3bc55cb69a6cc650a123fec51480c3`. The feature hash was verified. No locked-test inference occurred.

## 2026-12-26 - D11 resolution audit and controlled fine-tune

Stopped MIL development after the D10 gates failed. The [D11 audit](../artifacts/audits/binary-d11-20261226/analysis.json) records header dimensions by source, grade and split. Direct-source train candidates with both dimensions at least 512 included 2,724/2,762 APTOS, 19,967/19,987 EyePACS and 8,794/8,794 MMRDR CFP. Dimensions cannot prove native optical detail. Raw and cached hashes matched for 1,437 APTOS/MMRDR development images.

The saved D10 global512 versus D6 predictions were compared directly with paired known-group bootstrap intervals on 607 check images. Grade 2 recall was 87/134 versus 80/134 at separately calibrated thresholds, with a difference interval of -1.42 to +12.23 pp. Specificity was 95.52% versus 96.52%. This weak result prompted a bounded matched fine-tune, not scaling. D6 at threshold 0.5 missed 49/199 MMRDR grade 2 cases versus 8/91 APTOS. Raw sharpness and brightness proxies did not explain the MMRDR errors. Source grading, case mix and patient links remain unresolved.

The one-epoch D11 pilot trained 384 and 512 from D6 on the same 2,049 grouped training images, batch 2 with accumulation 4. Both scored the same 6,616 development rows. At separate calibration-selected thresholds, full-development D6 / fine384 / fine512 accuracy was 91.70% / 91.60% / 91.20% and AUC was 0.95631 / 0.95615 / 0.95207. On the 3,274-row check, fine512 detected 435/615 grade 2 cases versus 455/615 for fine384 and 458/615 for D6. Its paired grade 2 difference interval versus fine384 was -6.31 to 0.00 pp. AUC and grade 2 promotion gates failed. Decision NO-GO for scaling. The previous short GTX 1650 probe measured 168 MiB peak allocated at 512, and actual pilot times including evaluation were 97 and 112 seconds for 384 and 512.

[Full development metrics and checkpoint hashes](../artifacts/audits/binary-d11-20261226/full-development-calibrated.json), [paired check and gates](../artifacts/audits/binary-d11-20261226/fine-tune-comparison.json), [D11 runbook](BINARY_D11_RUNBOOK.md). Checkpoints remain in `%LOCALAPPDATA%/RetinaBench/d11-fine-384-v1/latest.pt` and `d11-fine-512-v1/latest.pt`. D6, D7 and D8 were preserved. No locked-test inference occurred. Reused development, a source-selected training sample, fixed-threshold intervals and unknown patient links limit the conclusions. D6 remains provisional. Seek independent source evaluation and expert review of grade 1/2 disagreements before clinical claims.

## 2026-12-26 - Boundary audit and D11/D12 decision

Reviewed the pinned binary-v2 train/development manifest, saved D1–D10 evidence and the completed D11 matched pilot. The [decision report](BOUNDARY_D11_D12_DECISION.md) reconciles historical source quarantine and train-only additions. The [aggregate manifest audit](../artifacts/audits/binary-boundary-20261226/manifest-boundary-audit.json) records source/grade/quality slices and exact-hash checks. Grade 1 and 2 accounted for 441/551 D6 errors at threshold 0.5. Recorded hashes showed no exact conflicts in the current indexed train/development rows. Mixed known groups can contain different eyes or visits, and labels remain unadjudicated.

D11 512 versus fine384 was NO-GO under the newly specified retrospective gates. At descriptively matched 95.03% check specificity, grade 2 detection was 460/615 versus 471/615, with paired difference interval -5.69 to +2.64 pp. AUC delta was -0.00226 and calibration-threshold errors were 293 versus 278. [Paired evidence](../artifacts/audits/binary-boundary-20261226/d11-vs-384.json) and [D6 comparison](../artifacts/audits/binary-boundary-20261226/d11-vs-D6.json) preserve the gates.

Earlier five-grade objectives used cumulative probabilities derived from softmax. No dedicated monotonic four-threshold head was found in reviewed prior runners. Prepared D12 with a monotonic head anchored to D6's binary logit at grade >=2. The bounded 32-image GPU probes passed for D11 384/512 and D12 384. [Smoke evidence](../artifacts/audits/binary-boundary-20261226/smoke.json) records memory and throughput. Two synthetic tests passed. No D12 pilot or full training was launched. D12 is GO for a manual bounded pilot only. Keep D6, D7, D8 and the prior D11 checkpoints intact. Checkpoints remain under %LOCALAPPDATA%/RetinaBench, as documented in the [runbook](BOUNDARY_D11_D12_RUNBOOK.md). No locked-test images, labels or predictions were evaluated. Unknown patient links, source grading and repeated development selection remain unresolved.

## 2026-12-27 - Private Android research demo integration (initial milestone)

Inspected the existing project and confirmed the D6 checkpoint SHA-256
996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431.
The D11 matched fine-tuning study was NO-GO; D12 remains separate. The legacy
web/API prototype uses an older model and was not modified. Added a separate
mobile/ Kotlin Android research project, SHA-pinned export and curated case
packaging tools. ONNX 1.19.1 and ONNX Runtime 1.20.1 installed into a separate
mobile/.export-deps folder; the training venv was not modified.

D6 CPU ONNX export passed checker and synthetic tensor parity (three arrays;
maximum absolute score delta ~0.00002277). Local exported model SHA-256
123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7,
size 16,038,074 bytes; input RGB NCHW float32 [1,3,384,384], x/127.5-1,
internal ImageNet normalization and sigmoid output. No locked-test rows or
images were accessed; no model training was started. Synthetic parity does
not establish image-level or mobile parity. The gallery packaging code accepts
only exact train/development manifest rows with explicit source permission and
attribution; no gallery photos bundled yet. App checks hashes and parity
before displaying a research prediction. Python syntax and case-tool help passed.
First offline Gradle build failed because cached Kotlin dependencies were missing.
APK build/device verification are separate pending gates. See MOBILE_RELEASE_PLAN.md.

Build follow-up: online Gradle 8.9 assembleDebug succeeded (35 tasks; 55 s).
APK mobile/app/build/outputs/apk/debug/app-debug.apk, 89,645,354 bytes,
SHA-256 d614a41845b38a93621d23126db6d468aa8a502f720212e80fbdc288b82b05d8.
APK signing verifier passed v2. APK asset checksum matches the exported ONNX
and metadata. Native ABIs arm64-v8a, armeabi-v7a, x86 and x86_64 are bundled;
aapt reported no permissions. No case gallery assets present. AGP 8.7.3 warns
that compileSdk 36 exceeds its tested SDK 35; upgrade/align tools before final
release. APK compiled, but not installed or run on a phone, and no Android
runtime or real-image parity was claimed.

## 2026-12-26 - D12 completed and E1 prepared

D12 completed the 2,049-row ordinal pilot and scored 6,616 development rows. At 0.5, D12 achieved 91.63% accuracy, 76.29% sensitivity, 96.63% specificity and AUC 0.95576. D6 achieved 91.67%, 78.69%, 95.91% and AUC 0.95631. D12 made 554 errors versus 551 for D6. At descriptively matched check specificity, D12 detected 468/615 grade 2 cases versus 471/615 for fine384 and 470/615 for D6. The paired D12-minus-fine384 grade 2 interval was -2.50 to +0.67 pp. D12 failed the grade 2, AUC-point and error-count gates. [D12 comparison](../artifacts/audits/binary-d12-20261226/d12-vs-fine384.json), [D6 comparison](../artifacts/audits/binary-d12-20261226/d12-vs-D6.json).

D12 checkpoint remains at %LOCALAPPDATA%/RetinaBench/d12-ordinal-384-pilot-v1/latest.pt. D6 remains provisional and D12 scaling is NO-GO. The [CPU operating-point and source review](../artifacts/audits/binary-d12-20261226/options.json) shows that lowering the D6 threshold can reduce missed positives while increasing false positives. It does not improve ranking AUC.

Prepared E1 as a matched source-weighted binary pilot, with the same D11 fine384 training sample and schedule. The disposable 8-image GPU smoke passed and saved no model. E1 pilot training has not started. Its source weighting could help or harm performance. [Decision and priorities](EXPERIMENT_E_DECISION.md), [manual runbook](EXPERIMENT_E_RUNBOOK.md). Independent grading and external validation remain priorities. No locked-test inference occurred.

## 2026-12-27 - E1 completed and bounded E2 launched

E1 completed with 91.58% full-development accuracy, 79.61% sensitivity, 95.49% specificity and 0.95613 AUC at threshold 0.5. The [matched comparison](../artifacts/audits/binary-e1-20261227/e1-vs-fine384.json) found 278 errors for both E1 and fine384 on the calibration-threshold check. E1 corrected two and introduced two errors. At matched specificity it detected 470/615 grade 2 cases versus 471/615, with paired recall interval -1.13 to +0.54 pp. The [D6 comparison](../artifacts/audits/binary-e1-20261227/e1-vs-D6.json) also failed promotion. Keep E1 unscaled. Its checkpoint is %LOCALAPPDATA%/RetinaBench/e1-source-weighted-384-pilot-v1/latest.pt.

A bounded E2 pilot was launched after E1 failed. It compares matched BCE and within-source grade 1/2 pairwise ranking on the same 2,049 training rows, with 185 planned pairs from distinct known groups. No locked test was used. [E2 runbook](EXPERIMENT_E2_RUNBOOK.md). E2 results are pending.

## 2026-12-27 - E2 completed, NO-GO for scaling

Both bounded E2 arms completed. The [full-development summary](../artifacts/audits/binary-e2-20261227/full-development-summary.json) records checkpoint hashes and fixed-0.5 metrics. E2 control scored 91.48% accuracy, 81.70% sensitivity, 94.67% specificity and 0.95612 AUC. E2 ranking scored 91.61%, 81.63%, 94.87% and 0.95608.

On the 3,274-row check, ranking and control each detected 472/615 grade 2 cases at descriptively matched 95.03% specificity. The paired recall difference interval was -0.93 to +0.68 pp. At separate calibration-selected thresholds, ranking corrected five and introduced two errors, giving 279 versus 282. Against D6 it made 279 versus 275 errors. The grade 2 gain, positive lower interval and AUC-point gates failed versus control. [Paired control comparison](../artifacts/audits/binary-e2-20261227/rank-vs-control.json), [D6 comparison](../artifacts/audits/binary-e2-20261227/rank-vs-D6.json).

Keep D6 provisional. E1 and E2 remain unscaled. The E2 checkpoints are %LOCALAPPDATA%/RetinaBench/e2-boundary-control-pilot-v1/latest.pt and e2-boundary-rank-pilot-v1/latest.pt. The E1 checkpoint is in e1-source-weighted-384-pilot-v1/latest.pt. [E2 runbook](EXPERIMENT_E2_RUNBOOK.md). No locked-test inference occurred. The small selected cohort and repeated development use limit evidence. Prioritize source-stratified blinded label review and independent validation before more tuning.

## 2026-12-27 · Offline Android demo and overlap audit

Inspected the existing Android shell, D6 export, saved D6 metrics and D12
comparison. Retained D6 as a provisional research baseline. D12's matched
check made 283 errors versus 275 for D6 and failed promotion. No checkpoint
was replaced and no training was launched.

Built a native offline gallery, zoom viewer, local ONNX inference, reference
reveal, attribution, evidence dashboard and parity checks. Bundled four
public-domain/CC BY illustrations with source credits. Numeric reference grades
were unavailable for those illustrations and remain explicitly unassigned.
The original APK was preserved under %LOCALAPPDATA%/RetinaBench/mobile-builds.
The new debug APK is mobile/app/build/outputs/apk/debug/app-debug.apk.

The read-only [DDR/MMRDR audit](evidence/mobile-20261227/ddr-mmrdr-summary.json)
examined 3,383 DDR train and 9,911 MMRDR train/development images from the
pinned train_val manifest. It identified 2,267 pixel-similar pairs, including
264 cross-split pairs and 25 cross-split binary disagreements. The
[development breakdown](evidence/mobile-20261227/ddr-mmrdr-development.json)
links 264 distinct development rows to DDR training candidates. These matches
are heuristic and require human review. No labels were changed. The D6
development metrics may be optimistic. The app displays the overlap warning.

The debug build and offline emulator checks are recorded in the
[mobile verification report](MOBILE_VERIFICATION_REPORT.md) and
[QA captures](screenshots/mobile-20261227-final/verification.json). A physical
phone was not connected. Physical latency, memory, accessibility and thermal
behavior remain unverified. Conditional GO is limited to a private software
demo. Clinical and public distribution remain NO-GO. No locked-test data was
opened during this work.

Final QA passed on the Android 16 x86-64 emulator with Wi-Fi and mobile data
disabled. All four prepared illustration tensor hashes and output scores
matched Python within the configured tolerance. Three synthetic RGB vectors
passed with maximum score difference 0.000005. The invalid-dimension check
rejected its input. The three-run ONNX-only mean was 220.4 ms on the emulator;
physical latency remains unknown. Android lint finished with 0 errors and
2 warnings. The [build record](evidence/mobile-20261227/build-verification.json)
pins the APK SHA-256 and permissions. No phone was available.

## 2026-12-27 · Phone feasibility and storage review

The Realme C55 has a standard 64 MP camera and no documented fundus imaging
mode. Smartphone fundus photography generally needs appropriate optics and a
trained operator. The existing APK has no capture integration. A compatible
ophthalmic attachment would require separate testing and clinical validation.

The [read-only storage review](STORAGE_REVIEW_20261227.md) inventories 175,118
files and compares the pinned train/development native index with current paths.
It identifies active raw sources, historical-only material and candidates for
external archiving. A [byte comparison](evidence/fdr26-archive-copy-20261227.json)
matched all 3,000 FDR26 JPGs to the local original ZIP. No data was moved or
deleted. Locked-test rows were not opened.

## 2026-12-27 · Quasarix local evaluation workstation

The linked master plan replaces the mobile-camera direction with a private
localhost evaluation workstation. Created branch `quasarix-local-workstation`
in the existing repository, which had no commits. The previous Android app,
APK, training code and checkpoints were preserved. No training was launched.

Implemented local React/FastAPI UI, pinned D6 ONNX inference, bounded image
and CSV import, exact duplicate and known-lineage hash checks, metadata-free
stored pixel copies, run history, case inspection, reference reveal, metrics,
charts and JSON/CSV/HTML exports. Run copies can be deleted after confirmation.
The [runbook](QUASARIX_RUNBOOK.md) describes setup and limitations.

The D6 checkpoint and ONNX hashes were verified. Four open illustrations
matched saved Python tensor hashes and PyTorch scores within 0.0001. A fresh
ONNX CPU pass over the pinned 6,616 reused development images verified every
image hash and reproduced 4,784 TN, 204 FP, 347 FN and 1,281 TP. Accuracy was
91.67%, sensitivity 78.69%, specificity 95.91% and ROC-AUC 0.9563. The
335.81-second run included image reads and concurrent QA. Aggregate evidence
is in [the development report](evidence/quasarix-development-20261227.json).
Private case predictions are under
`%LOCALAPPDATA%\QuasarixRetina\evidence\d6-development-20261227\`.

Grade 2 accounted for 315 false negatives and grade 1 for 126 false
positives. The prior DDR/MMRDR overlap audit and inherited archive mappings
remain unresolved. These reused development results may be optimistic.
No labels were changed and the locked test was not opened or evaluated.

Unit, parity, production build and local browser QA are recorded in
[the verification report](QUASARIX_QA_REPORT.md). Independent provenance,
near-duplicate review, clinical gradability and network-disabled testing
remain open. Conditional GO covers a private research demo only. Clinical
and public release remain NO-GO.

### Quasarix final verification

The production build, five Python tests and four Playwright tests passed.
An early JSX build error was fixed. A browser request check initially treated
a local blob preview as external. The corrected test passed with non-local
browser requests blocked. The final report records the remaining OS-level
offline test and independent-cohort limitations. No locked test was accessed.

### 2026-12-27 — Quasarix product refinement

Redesigned the local workstation and added read-only development error inspection, batch preflight and evidence exports. Verified the frozen D6 ONNX against PyTorch on four permission-cleared illustrations. The maximum score difference was 0.00002289. CPU ONNX throughput was 28.85 images/s in the short benchmark. The audit and limitations are in [the refinement report](QUASARIX_REFINEMENT_QA_20261227.md). No training or locked-test access occurred. D6 remains the active model. Private research demonstration is conditionally approved, with clinical release blocked by unresolved independent validation and provenance.

## Quasarix portfolio V1 · 2026-12-28

Reworked the local dashboard into an ivory and terracotta, evidence-first workstation. Added interactive evidence plots, a source and grade error explorer, model comparison, training history and reproducible report exports. Existing checkpoints and historical experiments remain intact.

A 10-image reused-development batch matched saved D6 predictions exactly. The QA run found and fixed a completion-state race and an HTML export formatting error. The production build, metric recomputation, preprocessing checks and browser tests were exercised. [QA report](QA_REPORT.md) · [Portfolio case study](PORTFOLIO_CASE_STUDY.md) · [Evaluation report](EVALUATION_REPORT.md).

The [recorded walkthrough](videos/quasarix-v1-demo.webm) uses a bundled illustration and synthetic labeled images. Private development images were blocked during recording. No training or locked-test evaluation occurred. D6 checkpoint `%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt` remains frozen.

Conditional GO covers a private research demonstration. Independent cohort validation, provenance and clinical gradability remain unresolved. Clinical use and public patient-data deployment remain NO-GO.

## 2026-12-29 — Final Quasarix V1 refinement

Audited the existing workstation before extending it. Retained the data-first
overview, frozen inference, charts and historical registry. Added filtered
case exports, source/grade inventory, threshold and class-score analysis,
report navigation and explicit interrupted-run recovery. The
[feature audit](QUASARIX_FINAL_SPRINT_AUDIT.md) records working and unsupported
features.

The initial browser pass caught a navigation name collision. It was fixed and
the desktop suite passed at both sizes. A verification assertion initially
used the older 52,927 training count. The pinned binary-v2 manifest includes
3,749 additional train-only rows, bringing the count to 56,676. The 6,616
development rows and 6,615 reserved rows remain distinct.

The real 10-image development browser batch reproduced saved scores within
0.0001. The API parity check reported zero maximum difference. The frozen D6
checkpoint remains at
`%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt`.
The ONNX export remains unchanged. No training, regrading or locked-test
evaluation occurred.

See [QA](QA_REPORT.md), [evaluation](EVALUATION_REPORT.md), the
[case study](PORTFOLIO_CASE_STUDY.md) and the
[captioned walkthrough](videos/quasarix-final-demo.webm). Conditional GO is
limited to a private research demo. Independent validation, clinical review
and an OS-disconnected deployment check remain outstanding.

## 2026-12-29 — Algonova data preparation

Reconciled the pinned binary-v2 train/development manifest, source accounting,
saved run metadata and earlier exposure notes. The 6,616 development rows are
reused. The 6,615 reserved rows remain locked. Earlier internal tests were
reported under older splits, so cross-version exposure remains unresolved.
No locked rows or predictions were opened during this audit.

Prepared a private seed-42 demo pack of 25 development images, five per grade.
Selection used reference grades and deterministic ranking without reading
predictions. All 25 image hashes were verified. Display rights remain
unconfirmed. The pack lives in
`%LOCALAPPDATA%\QuasarixRetina\demo-packs\algonova-v1-seed42`.

No independent source was verified. IDRiD is the first candidate pending
acquisition, permission and overlap review. Messidor-2 labels were found by
name in the local tree and mBRSET requires credentialed access. No training
or inference was launched. D6 remains frozen at threshold 0.50, with checkpoint
`%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt`.

See [readiness and demo instructions](ALGONOVA_DATA_READINESS.md) and the
[aggregate exposure audit](evidence/algonova-exposure-20261229-v2.json).

## 2026-12-29 — Quasarix functional audit access block

Performed static route, control, test and launch-configuration inventory. Read-only
SHA-256 checks matched the pinned D6 ONNX and train/validation manifest. No
automated test, build, server, inference or screenshot ran: `.venv-gpu` points
to a missing Python 3.11 runtime, while available Python 3.13 lacked
`onnxruntime`; the existing venv packages also failed a `pydantic_core` import
under 3.13. No test cohort, locked-test data, existing history or run store was
accessed. Detailed outcomes and unresolved checks are in
[`functional-audit.md`](../audit-test-artifacts-20261229/functional-audit.md).

## 2026-12-30 — Quasarix AI That Can Be Audited

Retained the workstation and frozen D6-B1 model. Added an Evidence Passport
to the overview, development evidence and completed local runs. The summary
exposes cohort role, denominators, metrics, false negatives, limitations and
inspection/export actions. Missing fields remain explicitly unavailable.

The available privacy stage passed all seven file hashes. Its backend was older
than the current source, so we rebuilt the current source to preserve newer
label matching safeguards. A separately named Skydive candidate could not be
identified. The served build fingerprint and evidence are recorded in the
[release report](QUASARIX_AUDITABLE_RELEASE_20261230.md).

Desktop browser checks passed 19/19 at each of 1440 × 900 and 1920 × 1080.
Three Python tests, four illustration parity checks, a synthetic process-restart
and resume test, and the 10-case previously used development batch passed.
The local service returned HTTP 200 with the pinned model ready.

The private seed-42 demo pack passed its 25 image and label checks, five per
grade. Display rights remain unverified. The checkpoint at
`%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt`
and the ONNX hash were verified. No training or locked-test evaluation occurred.
Independent evaluation and a physically network-disconnected check remain open.

## 2026-12-30 — Repository publication preparation

Prepared the source and documentation for the requested GitHub repository.
Excluded model weights, APKs, raw datasets, private stores and duplicate audit
staging copies. Included the four attributed illustration assets and their
metadata. The local model and development artifacts remain required for the
full workstation workflow. No training or locked-test access occurred.
