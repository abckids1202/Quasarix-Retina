# Deadline decision plan

## Objective and limits

Aim for greater than 90% five-grade DR accuracy on independent patients, with meaningful detection of severe disease. This is an aspirational research target. Current results do not support a forecast above 90%. No amount of training guarantees it. Keep five-grade results separate from binary referral experiments. A retinal photograph cannot establish a diagnosis of diabetes.

The deadline deliverable is a reproducible research demo, a frozen model and an honest report. Clinical use needs appropriate clinical studies, review and applicable authorization.

## Starting evidence

| Run | Best QWK checkpoint accuracy | QWK | Macro F1 | Status at review |
| --- | ---: | ---: | ---: | --- |
| A, scratch 384 | 71.90% | 0.6664 | 47.64% | Early stopped |
| B, scratch 512 | 70.92% | 0.6554 | 46.24% | Session 5 paused |
| C, self-supervised scratch | 71.02% | 0.6304 | 47.59% | 15 epochs complete, paused |
| D, ImageNet EfficientNet-B0 | 79.47% | 0.7794 | 58.66% | 4 epochs complete, paused |

All are internal validation results, with different training budgets. C accuracy is for the QWK-selected epoch 13. D epoch 4 accuracy fell to 78.19% and QWK to 0.7611. D's selected grade 1/3/4 recalls are 27.61% / 31.05% / 62.09%. The majority-grade baseline on this validation set is 66.85%. D is the current candidate, not a clinically reliable system.

## Allocate the remaining time

Set the actual deadline and available GPU hours before launching. Use the following as an example for 24 GPU hours, with a separate wall-clock allowance for data preparation and the presentation.

| Work | GPU hours | Decision |
| --- | ---: | --- |
| D continuation or short fine-tune comparison | 6 | Check after each completed epoch |
| One alternative configuration | 6 | Launch only if diagnosis supports it |
| Best candidate confirmation | 6 | Repeat with another seed if affordable |
| Final evaluation and contingency | 6 | Protect this reserve |

For a 12-hour budget halve the experimental allocations and protect at least 2 hours for evaluation. For 48 hours expand only the winning experiment and independent checks. Time estimates depend on actual throughput. D initially took roughly 1.5–2 hours per epoch including validation. Measure two recent epochs before committing. Do not spend the entire budget waiting for a 20-epoch run.

## Decision gates

1. **Before training** verify the checkpoint, manifest hashes, class counts, GPU availability, available disk, and split integrity. Save the current best and record the run settings. If any integrity check fails, halt the affected run.
2. **Pilot** run 2–3 full epochs or a predeclared smaller development subset, retaining all grades. Keep a fixed representative validation set. A subset result is preliminary and cannot establish final performance.
3. **Continue** when validation QWK and macro F1 improve or severe-grade recall improves without a substantial drop in other metrics. Compare against D's epoch 3. Look at multiple epochs, not just training loss.
4. **Review** if two consecutive validations decline or gains are tiny. A working heuristic is less than 0.5 percentage points accuracy improvement and less than 0.01 QWK improvement across three evaluations. These are scheduling triggers, not statistical significance thresholds.
5. **Redirect** when the pilot fails to beat the baseline, error patterns persist, or remaining time cannot support a fair comparison. Preserve checkpoints and change one factor at a time. Never discard a run solely because its first epoch is below 90%.
6. **Freeze** the chosen checkpoint and preprocessing. Reserve time for one held-out evaluation and, if available, independent external testing. Report uncertainty and failure cases. If 90% is not demonstrated, report the observed result honestly.

The existing D runner selects best QWK with macro F1 as a tie-breaker. Its early stopping monitor is 0.7 QWK + 0.3 macro F1 with patience 5. The six-hour guard pauses a session. These mechanics differ from the proposed decision gates and do not automatically implement them.

## Experiment sequence

### D0 · baseline

Retain the current D checkpoint and history. Resume with `scripts/run_retina_d.ps1` only if choosing to spend the next budget on D0. Its current saved state is paused after four completed epochs plus 1,504 images of epoch 5. Keep the original configuration and output path when resuming.

### D1 · targeted fine-tuning

Create a separate output folder and new experiment signature. Initialize from D0's best checkpoint. Reset the optimizer for this new experiment. Try a lower backbone learning rate (for example 3e-5) and a higher head rate (3e-4), with 1–2 warmup epochs and cosine decay. Compare against continuing D0 at matched compute. D0 already uses whole-network fine-tuning and a warmup/cosine schedule, so differential learning rates are the main new variable. The current runner does not implement this branch yet.

### D2 · loss and imbalance

If mild/severe recall remains low, compare ordinary cross-entropy against the current weighted ordinal objective, then optionally moderate class weights. Use the same split, initialization and budget. Track false positives, severe misses and macro F1 alongside accuracy. Avoid simultaneous aggressive sampling and inverse-frequency weighting. Choose on validation only.

### D3 · resolution and preprocessing

If high-resolution source images are available, compare 384 and 512 pixels on the same patients with the same training budget. The existing standardized cache is 512px. Upscaling cannot recover detail lost earlier. Inspect crop and contrast preprocessing for lesion loss. Consider larger inputs only if memory and measured runtime permit.

### D4 · additional verified data

Audit incoming data first. Prioritize unique, expert-graded mild, severe and proliferative images from different sources. Compare the original training set against the augmented training set on the unchanged validation split. Add new examples only to training after overlap checks. Preserve source-specific results and report changes in class prevalence.

### D5 · alternate backbone

If D1–D4 plateau and budget allows, try one pretrained ResNet-50 or EfficientNet-B2 using the same protocol. A larger model costs more memory and time. Benchmark a short batch before committing. Retina-pretrained weights may be useful if their license and training provenance allow independent evaluation. Never use external test images for pretraining.

### D6 · error analysis and ensemble

Inspect confusion matrices and source-specific performance. Review high-confidence mistakes with qualified graders when possible. Examine image quality, label conventions and confusion between adjacent grades. Consider averaging probabilities from two independently trained models only if validation improves and inference cost is acceptable. Validate the ensemble before freezing.

## Incoming datasets

Candidate sources include [DDR](https://github.com/nkicsl/DDR-dataset), [DeepDRiD](https://github.com/deepdrdoc/DeepDRiD/releases), [IDRiD](https://idrid.grand-challenge.org/) and [MESSIDOR-2 adjudicated grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) with [matching images](https://www.adcis.net/en/third-party/messidor2/). Some may already exist in the archive. MESSIDOR-2 can be reserved for external testing if independent. Check each license and intended use.

1. Store originals in separate read-only source folders. Record URL, version, license, download date and checksum.
2. Confirm image ID to grade joins and grading scale from original documentation. Keep ungradable and unknown labels separate. Do not infer grades from filenames alone.
3. Deduplicate exact and transformed copies against all existing splits. Group known patients, both eyes and visits. Review candidate matches; avoid loose transitive hash clustering. Unknown patient identity remains a limitation.
4. Keep the current validation/test cohort locked. Any overlap or ambiguous linkage is excluded from new training. If old split integrity is invalidated, document the issue and establish a new independent evaluation cohort.
5. Produce counts by source and grade, exclusions and reasons, hashes and split overlap report. Preserve originals and audit logs. Do not silently relabel or overwrite manifests.
6. Use verified training-only additions for supervised learning. Unlabeled data may enter self-supervision only after eligibility and overlap review. Never treat pseudo-labels as expert labels.

The raw inventory has 388,134 images. The earlier selected audit verified 66,162 of 265,342 candidate rows; four quality exclusions left 66,158. Many raw images are duplicates or unverified. There is no defensible 350k independent labeled training set yet.

## Evaluation and acceptance

- Report accuracy, QWK, macro F1, balanced accuracy, per-grade precision/recall/F1 and 5x5 confusion matrix. Also report severe/proliferative misses and source-specific results.
- For a separately defined referral task, specify the grade threshold and report sensitivity, specificity, AUROC and coverage. Grade-only labels cannot establish macular edema.
- Use patient-level confidence intervals or grouped bootstrap when identifiers exist. State the image-level limitation otherwise. Compare models on the same validation cases using paired patient-level resampling where possible.
- Fit calibration or decision thresholds on validation only. Never tune on the held-out test or external cohort. Record rejected and ungradable images and coverage.
- A 90% claim requires the stated metric on a prespecified independent cohort with uncertainty and adequate class performance. A high aggregate score alone does not establish clinical safety. If the target is missed, deliver the actual results and limitations.

## Operations

Keep one training process on the laptop GPU. Checkpoint before shutdown. Preserve `latest.pt`, `best_qwk.pt`, history, config and manifest hashes. Change configuration only in a new experiment directory. Measure actual throughput and time to validation. Session time limits can pause otherwise healthy runs.

Summarize saved histories without running inference using

```powershell
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Run = Join-Path $env:LOCALAPPDATA "RetinaBench\efficientnet-b0-d"
& $Py .\scripts\retina_run_review.py --history "$Run\history.json" --budget-hours 12 --hours-per-epoch 1.6
```

The script reports observed metrics and a budget estimate. It does not forecast final accuracy. See [Project Journey](PROJECT_JOURNEY.md) for decisions and [D runbook](RETINA_EXPERIMENT_D.md) for launch instructions.

## References

- [CLAIM 2024 reporting guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)
- [DR grader variability and reference standards](https://www.aaojournal.org/article/S0161-6420%2817%2932698-2/abstract)
