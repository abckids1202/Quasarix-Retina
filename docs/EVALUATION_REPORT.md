# Binary development evaluation

## D5/B0 · 2026-12-25

The D2 five-grade checkpoint was evaluated on 6,616 reused development images. The score is the sum of softmax probabilities for grades 2–4. The decision threshold was fixed at 0.5. This is an internal development estimate. The checkpoint had previously been selected using this partition.

| Metric | Result |
| --- | ---: |
| Accuracy | 91.49% |
| Sensitivity | 75.98% |
| Specificity | 96.55% |
| Balanced accuracy | 86.27% |
| Precision | 87.79% |
| F1 | 81.46% |
| ROC-AUC | 0.9459 |
| PR-AUC | 0.8943 |
| Brier score | 0.06525 |
| Majority baseline | 75.39% |

Confusion counts are TN 4,816, FP 172, FN 391 and TP 1,237. Grade-specific binary correctness was 97.65% for grade 0, 87.96% for grade 1, 67.72% for grade 2, 91.53% for grade 3 and 94.95% for grade 4. The grade 2 boundary is the main missed-positive group. Source-specific results and reliability bins are in the evidence files.

The approximate 95% known-group bootstrap intervals were 90.54–92.40% for accuracy, 72.93–78.66% for sensitivity and 95.96–97.18% for specificity. These intervals cannot account for unknown patient links or model-selection bias. All eligible development rows were scored. Real-world rejection and abstention were not evaluated.

Evidence · [metrics](../artifacts/audits/binary-release-20261225/d5-validation-metrics.json), [calibration and intervals](../artifacts/audits/binary-release-20261225/d5-calibration-uncertainty.json), [GPU benchmark](../artifacts/audits/binary-release-20261225/benchmark.json).

## D6/B1

The run completed after four of six planned epochs, stopping at patience 3. The selected checkpoint is **epoch 1, head-only**. Fine-tuning epochs 2–4 did not beat its validation ROC-AUC. Its SHA-256 is `996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431` and it is stored in `%LOCALAPPDATA%/RetinaBench/binary-d6-b1-e6-h1-m4-a4-p3-seed42/best_auc.pt`.

| Metric at 0.5 | D5 | D6 | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 91.49% | 91.67% | +0.18 pp |
| Sensitivity | 75.98% | 78.69% | +2.70 pp |
| Specificity | 96.55% | 95.91% | −0.64 pp |
| Balanced accuracy | 86.27% | 87.30% | +1.03 pp |
| Precision | 87.79% | 86.26% | −1.53 pp |
| F1 | 81.46% | 82.30% | +0.84 pp |
| ROC-AUC | 0.9459 | 0.9563 | +0.0104 |
| PR-AUC | 0.8943 | 0.9045 | +0.0102 |
| Brier | 0.06525 | 0.06280 | −0.00245 |

D6 has TN 4,784, FP 204, FN 347 and TP 1,281. It missed 44 fewer positives and produced 32 more false positives than D5. Grade 2 correctness rose from 67.72% to 71.44%. Grade 1 is in the negative group and correctness fell from 87.96% to 77.70%.

Paired known-group bootstrap intervals for D6 minus D5 were −0.32 to +0.73 pp for accuracy, +1.33 to +4.32 pp for sensitivity, −1.14 to −0.16 pp for specificity, and +0.0051 to +0.0164 for ROC-AUC. These exploratory intervals omit unknown patient links and selection bias from repeated use of development data. The small accuracy gain is uncertain. The selected head improves ranking on this partition.

Performance varies by source. EyePACS sensitivity fell from 72.30% to 68.84% on 491 positives, while APTOS sensitivity rose from 79.26% to 92.59% on 135 positives. MMRDR CFP rose from 78.95% to 83.59% on 323 positives, with specificity falling from 94.08% to 91.94%. Cropped EyePACS is related to EyePACS and is not an independent cohort.

An exploratory threshold sweep on the same development scores gave 90.05% sensitivity and 88.53% specificity at approximately 0.162, with 88.91% accuracy, 162 FN and 572 FP. This is an in-sample tradeoff, and the threshold has not been frozen or independently validated.

Evidence · [D6 metrics](../artifacts/audits/binary-release-20261225/d6-validation-metrics.json), [history](../artifacts/audits/binary-release-20261225/d6-history.json), [paired comparison](../artifacts/audits/binary-release-20261225/d6-paired-comparison.json), [calibration](../artifacts/audits/binary-release-20261225/d6-calibration-uncertainty.json), [threshold exploration](../artifacts/audits/binary-release-20261225/d6-operating-points-exploratory.json).

Keep the internal test locked until model, threshold, preprocessing and evaluation policy are frozen. External validation remains pending.

## 2026-12-25 · Cheap comparisons

Threshold selection, equal-weight D5/D6 averaging and horizontal-flip TTA were evaluated on a group-separated but previously exposed development check. The highest check accuracy was 91.84% for ensemble plus TTA versus 91.51% for D6 at 0.5. The paired difference interval included zero. D6 remains the simpler provisional candidate. Grade 2 accounted for 315 of 347 false negatives. See the [D7 runbook](BINARY_D7_RUNBOOK.md) and [aggregate comparison](../artifacts/audits/binary-release-20261225/cheap-experiments-report.json). No threshold was frozen and no test set was scored.

## 2026-12-26 - D7 and D8 pilot

D7's selected head-only checkpoint achieved 91.35% accuracy, 82.62% sensitivity, 94.21% specificity and 0.95636 ROC-AUC at 0.5. D6 achieved 91.67%, 78.69%, 95.91% and 0.95631. D7 traded 85 more false positives for 64 fewer false negatives. The group-separated exploratory check found no clear accuracy gain. [Paired comparison](../artifacts/audits/binary-release-20261226/d6-d7-comparison.json).

The matched 4,096-image D8 pilot increased fixed-threshold accuracy from 89.65% to 90.51% and sensitivity from 64.13% to 68.92%. The calibrated check accuracy difference was approximately 0.09 pp. The pilot uses a smaller training budget than D6 and cannot establish full-run superiority. [Pilot comparison](../artifacts/audits/binary-release-20261226/d8-pilot-comparison.json).

All results reuse development data. Known-group intervals cannot account for unknown patient relationships or repeated selection. No new test inference occurred. See the [D8/D9 runbook](BINARY_D8_D9_RUNBOOK.md).

## 2026-12-26 - Full D8 grade-boundary sampling

On the reused 6,616-image development set at threshold 0.5, D8 scored 91.63% accuracy, 82.00% sensitivity, 94.77% specificity and 0.95529 ROC-AUC. D6 scored 91.67%, 78.69%, 95.91% and 0.95631. D8 missed 293 positives versus 347 for D6, with 261 false positives versus 204. The paired exploratory accuracy interval on the development check was -0.56 to +0.43 percentage points. At the calibration-selected 90% sensitivity operating point, D8 did not improve check specificity. Keep D6 provisional.

D8 sampled 56,676 training draws with replacement, covering 34,889 distinct images. D6 used the full training set, so this comparison changes both sampling weights and coverage. One seed and reused validation limit conclusions. The D8 checkpoint is `%LOCALAPPDATA%/RetinaBench/binary-d8-boundary-full-e1-v1/head.pt`, SHA-256 `11c1233c4229487345b759a7485d0ede4481241980da5351ac36f6e516c6f223`. [Metrics](../artifacts/audits/binary-release-20261226/d8-full-metrics.json) and [paired comparison](../artifacts/audits/binary-release-20261226/full-trial-comparison.json) contain the aggregate evidence. No test inference occurred.

## 2026-12-26 - D9b and ensemble results

The DINOv2 Small frozen probe scored 85.40% accuracy, 63.70% sensitivity, 92.48% specificity and 0.86621 ROC-AUC on the full reused development set. It missed 591 positives. It used the same 4,096 selected training images as the uniform EfficientNet pilot, which had 0.95361 ROC-AUC on the exploratory check. DINOv2 used its default resize and center crop, while the EfficientNet pipeline used different preprocessing and a task-trained initialization. This is evidence against this specific probe, with those differences in mind. DINOv3 itself remains untested. [D9b metrics](../artifacts/audits/binary-release-20261226/d9b-probe-metrics.json), [matched-size comparison](../artifacts/audits/binary-release-20261226/d9b-matched-size-comparison.json).

An equal D6/D8 probability average scored 91.73% accuracy on full development, versus 91.67% for D6. The check-set accuracy difference was about +0.18 pp, with a paired interval of -0.12 to +0.49 pp. The added inference cost and uncertain gain do not justify adopting the ensemble yet. [Ensemble comparison](../artifacts/audits/binary-release-20261226/d6-d7-d8-ensemble-comparison.json).

Prepared a D9c diagnostic to change only the DINOv2 input from default center cropping to full-frame resizing. It uses the same sample and frozen model. D9c was started on development data only. No held-out test was accessed for these trials.

## 2026-12-26 - D9c result and decision

The full-frame DINOv2 probe scored 84.49% accuracy, 61.36% sensitivity, 92.04% specificity and 0.85797 ROC-AUC on reused development data. Default-crop D9b scored 85.40%, 63.70%, 92.48% and 0.86621. The snapshot and training selection matched. Full-frame resizing did not rescue this frozen probe. The classifier is `%LOCALAPPDATA%/RetinaBench/binary-d9c-full-frame-v1/classifier.joblib`. [Metrics](../artifacts/audits/binary-release-20261226/d9c-probe-metrics.json), [comparison](../artifacts/audits/binary-release-20261226/d9c-trial-comparison.json).

Keep D6 provisional. A useful next experiment is a bounded D10 global-plus-patch study after checking original image resolution and access. The standardized cache is 512 by 512 and cannot restore original detail. Compare against a matched global-only control, use image-level aggregation, and evaluate by grade and source. A higher resolution alone is not established to improve performance. No full D10 run or independent test evaluation has been performed.

## 2026-12-26 - D10 preparation

The primary-source D10-A resolution comparison used 513 training and 255 development images. Full-development AUC was 0.9637 at 384 and 0.9532 at 512. Calibration-only grade 2 recall on the small check was 19/28 and 17/28; actual specificity differed. The paired interval for the 512-minus-384 recall difference was -17.40 to 0.00 pp. Descriptive matched specificity gave different counts, so the result is inconclusive. [D10 report and evidence](BINARY_D10_RUNBOOK.md).

D10-B is prepared for manual extraction and head training. Its 12-image GTX 1650 probe projected approximately 18 minutes and 123 MiB of features. The direct-source sample is heavily biased toward MMRDR and APTOS. Scaling remains NO-GO until the matched pilot passes review. No MIL training or locked-test inference occurred.

## 2026-12-26 - D10-B completed

MIL increased grade 2 detection from 74/134 to 88/134 at calibration-selected thresholds, while check specificity fell from 97.01% to 95.52%, grade 1 false positives rose from 11/66 to 17/66 and AUC fell from 0.9700 to 0.9660. The paired grade 2 recall interval was +4.41 to +16.92 pp. At descriptively matched 95.02% check specificity, global 384 detected 95/134 and MIL 91/134. Check-label thresholds are descriptive only. Scaling and D10-C remain NO-GO. [Pilot report](../artifacts/audits/binary-d10-20261226/pilot-primary-report.json), [decision](../artifacts/audits/binary-d10-20261226/final-pilot-decision.json), [runbook](BINARY_D10_RUNBOOK.md).

## D11 resolution pilot · 2026-12-26

NO-GO for 512px scaling. On 6,616 reused development rows, with thresholds selected on a separate known-group calibration partition, D6 / fine384 / fine512 accuracy was 91.70% / 91.60% / 91.20%, and ROC-AUC was 0.95631 / 0.95615 / 0.95207. Fine512 detected 435/615 grade 2 check cases versus 455/615 for fine384 and 458/615 for D6. The paired 95% grade 2 difference interval versus fine384 was -6.31 to 0.00 percentage points. The short pilot does not establish generalization or clinical performance.

[Full development metrics](../artifacts/audits/binary-d11-20261226/full-development-calibrated.json), [paired check and gates](../artifacts/audits/binary-d11-20261226/fine-tune-comparison.json), [source and native resolution audit](../artifacts/audits/binary-d11-20261226/analysis.json), [runbook](BINARY_D11_RUNBOOK.md). No locked-test inference was performed.

## Boundary review · 2026-12-26
D11 512 remains NO-GO against matched fine384 under the new retrospective gates. Matched-specificity grade 2 recall was 460/615 versus 471/615, with paired interval -5.69 to +2.64 pp. D12 is prepared and smoke-tested only. [Decision report](BOUNDARY_D11_D12_DECISION.md) and [manual runbook](BOUNDARY_D11_D12_RUNBOOK.md).

## D12 completion · 2026-12-26
D12 scored 91.63% full-development accuracy at 0.5, with 76.29% sensitivity, 96.63% specificity and 0.95576 AUC. Its paired promotion gates failed. [Decision](EXPERIMENT_E_DECISION.md), [comparison](../artifacts/audits/binary-d12-20261226/d12-vs-fine384.json).

## E1/E2 completion · 2026-12-27
E1 and E2 did not pass promotion. E2 rank scored 91.61% full-development accuracy at 0.5 versus 91.48% for its matched control. Matched-specificity grade 2 detection was 472/615 for both. [E2 evidence](../artifacts/audits/binary-e2-20261227/rank-vs-control.json).

### Quasarix refinement verification

See [the refinement report](QUASARIX_REFINEMENT_QA_20261227.md) for measured parity, runtime and research-only release status. The 6,616-image results remain reused development evidence. No locked test was evaluated.

## Quasarix V1 evidence review · 2026-12-28

The workstation displays frozen D6-B1 development results and links every confusion cell to matching saved predictions. The 6,616-row cohort contains 4,784 true negatives, 204 false positives, 347 false negatives and 1,281 true positives. Grade 2 accounts for 315 false negatives and grade 1 for 126 false positives.

The [metric verification](evidence/quasarix-metric-qa-20261228.json) recomputed the displayed aggregates, ROC and precision–recall curves, histogram and reliability bins from the checksum-pinned predictions. The [comparison snapshot](evidence/quasarix-research-20261228.json) records source artifact hashes and selects the recorded best-AUC epoch for D6 and D7. Other entries use their saved validation summaries. All use the same manifest and threshold 0.50. Training budgets differ, so the comparison does not establish causal superiority.

The [10-image real development batch](evidence/quasarix-real-batch-qa-20261228.json) reproduced the saved scores exactly. Selection spans two sources and five grades. It is a pipeline parity check and cannot estimate independent performance.

No model was retrained, no checkpoint was changed and no locked test was opened. Independent evaluation, source overlap review and clinical gradability review remain outstanding. See [QA](QA_REPORT.md) and the [portfolio case study](PORTFOLIO_CASE_STUDY.md).

## Final workstation review · 2026-12-29

The pinned D6-B1 reused-development snapshot remains the displayed evidence.
At threshold 0.50, 6,616 images yield 4,784 TN, 204 FP, 347 FN and 1,281 TP.
Accuracy is 91.67%, sensitivity 78.69%, specificity 95.91% and ROC-AUC 0.9563.
Grade 2 contributes 315 false negatives and grade 1 contributes 126 false
positives. Threshold sweeps are descriptive calculations from the same saved
scores. They do not change the frozen operating point or provide an independent
estimate.

The [sprint verification](evidence/quasarix-sprint-qa-20261229.json) checked
the filtered export and manifest totals. The comparison registry was rebuilt
byte-identically from saved artifacts. A real 10-image development browser
batch reproduced the saved predictions within 0.0001. These images were
previously used and cannot establish generalization. No locked-test evaluation
or model training occurred.

## Evidence Passport · 2026-12-30

The displayed results remain the pinned reused-development snapshot. The
Passport foregrounds 347 false negatives alongside 91.67% accuracy at threshold
0.50. No independent cohort has been verified and no locked-test evaluation
or training was performed. See the [release report](QUASARIX_AUDITABLE_RELEASE_20261230.md).
