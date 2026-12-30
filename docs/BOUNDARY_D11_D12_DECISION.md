# Grade 1–2 boundary review · 2026-12-26

## Decision

**NO-GO** for scaling D11 512px or restarting MIL. **GO** for a manual, bounded D12 ordinal pilot only. **NO-GO** for clinical deployment or claiming a 90–95% independent accuracy guarantee. D6 remains the provisional binary research baseline. No full training or locked-test inference was started during this review.

## Exact population and evidence

The reviewed binary-v2 manifest has SHA-256 `e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`. It contains 56,676 train and 6,616 development images. The separate locked split has 6,615 rows according to its existing manifest record and was not opened for this review. The target is source grade 0–1 versus 2–4. Grade 1 includes mild DR. These outputs cannot establish healthy eyes or diagnose diabetes.

| Grade | Train | Development |
| --- | ---: | ---: |
| 0 | 37,102 | 4,423 |
| 1 | 4,745 | 565 |
| 2 | 10,172 | 1,103 |
| 3 | 2,140 | 248 |
| 4 | 2,517 | 277 |

The [manifest audit](../artifacts/audits/binary-boundary-20261226/manifest-boundary-audit.json) contains the exact source × grade × split counts, mapping-rule counts, checksum references, native-header and quality slices, and source × grade × resolution × sharpness counts. The [D11 audit](../artifacts/audits/binary-d11-20261226/analysis.json) records the full header counts and raw/cache quality review. Per-image paths and predictions remain local.

At D6's fixed 0.5 threshold, 126/565 grade 1 images were false positives and 315/1,103 grade 2 images were false negatives. Together these account for 441/551 errors. Selected source counts follow.

| Source | Grade 1 false positives | Grade 2 false negatives |
| --- | ---: | ---: |
| APTOS | 14/29 | 8/91 |
| EyePACS | 17/180 | 140/371 |
| EyePACS cropped | 9/141 | 102/297 |
| MMRDR CFP | 59/134 | 49/199 |
| Moredataset3 Dataset2 | 13/49 | 8/42 |
| Augmented archive | 8/16 | 3/52 |
| Unified archive | 6/16 | 5/51 |

EyePACS and its cropped views are related sources. Their counts are not independent patients. MMRDR has a notable grade 1 false-positive rate and grade 2 miss rate relative to APTOS. Small denominators, case mix and source conventions complicate comparison. In pooled grade 2 slices, 190/681 images with native header short edge ≥768 were missed, versus 117/317 at 512–767 and 8/103 with unknown headers. Two below 512 were correct. These groups differ by source. Header size cannot establish true optical resolution. The cached sharpness tertiles had 117/396, 100/357 and 98/350 grade 2 misses. Brightness and sharpness are nonclinical proxies affected by preprocessing. MMRDR raw brightness and sharpness medians were similar for correct and missed grade 2 cases in the D11 review.

## Provenance reconciliation

- The [resolved provenance report](../artifacts/audits/retina-provenance-20261216/resolved_verified/provenance_summary.json) verified 66,162 of 265,342 selected rows and quarantined 199,180. This was an earlier population, including ambiguous augmented/unified archives and unmapped sources. Only source-linked subsets of inherited archives entered the verified population. Do not treat all archive rows as verified.
- The [Phase 2 gate](../artifacts/audits/retina-phase2-retry-phash-20261216/gate2_validation.json) reported 4,510 pixel-verified and 27,477 rejected candidate pairs. Similarity screening is heuristic. Phase 3 removed four nearly black images. D1 added 3,383 DDR and 366 DeepDRiD training-only images, giving 66,162 − 4 + 3,749 = 69,907 total rows across the historical splits. The 3,749 additions lack Phase 2 group lineage. The current analysis opens only the 63,292 train/development rows.
- The historical direct-source annotation check reported zero local conflicts for APTOS, EyePACS, cropped EyePACS and MMRDR. MMRDR's official per-image CSV was not independently compared. Inherited source-ID plus image-alignment matches are heuristic. Source labels have not been clinically adjudicated.
- Current indexed cache and raw hashes have zero repeated hashes or exact cross-split conflicts within the reviewed train/development index. Raw hashes cover 59,543 rows. This checks recorded hashes, not every raw file anew. The 1,366 mixed-grade and 652 mixed-binary known groups can contain different eyes or visits and do not establish label conflicts. Unknown patient links and re-encodings remain possible.
- Earlier [FDR/BMRD/SRahim review](../docs/RETINA_D4_INTAKE_RUNBOOK.md) found 62 conflicting FDR exact-hash groups, 45 BMRD groups with an incompatible four-level schema and two SRahim groups among 593 mapped rows. These are historical intake findings. They do not establish conflicts in the current manifest. FDR was tried in a separate D4 branch and is absent from binary-v2. BMRD and SRahim remain excluded. No automatic relabeling was performed.

## Experiment history

Names were reused when the endpoint changed. Five-grade and binary results measure different tasks.

| Stage | Evidence and decision |
| --- | --- |
| D1 | Five-grade EfficientNet fine-tune added screened DDR/DeepDRiD training rows. [Runbook](RETINA_D1_RUNBOOK.md) |
| D2 | One-epoch lower-rate continuation from D1 reached 79.75% accuracy and 0.8232 QWK. [Runbook](RETINA_D2_RUNBOOK.md) |
| D3 | Weighted ordinal control 77.37% accuracy, unweighted ordinal A 80.58%, CE B 80.55%. B changed multiple loss terms. Resolution and backbone comparisons were also explored. [Runbook](RETINA_D3_RUNBOOK.md) |
| D4 | FDR intake exposed large domain disagreement. Its screened additions did not establish label errors or generalization. [Intake](RETINA_D4_INTAKE_RUNBOOK.md) |
| D5/D6 five-grade | Weighted and source-family CE gave limited changes around 80.55% accuracy. Source review and color transfer did not resolve the domain gap. [Audit](RETINA_D5_LABEL_AUDIT_RUNBOOK.md) |
| D5/D6 binary | D5 summed D2 probabilities for grades 2–4. D6 trained a binary head and fine-tuned the retinal backbone. D6 reached 91.67% accuracy, 78.69% sensitivity and 95.91% specificity at 0.5 on reused development. [Target decision](ADR-001-BINARY-TARGET.md) |
| D7 | Positive-weighted BCE raised sensitivity to 82.62% and reduced specificity to 94.21%, with 91.35% accuracy. [Comparison](../artifacts/audits/binary-release-20261226/d6-d7-comparison.json) |
| D8 | Boundary sampling reached 91.63% accuracy, 82.00% sensitivity and 94.77% specificity. The D6/D8 average gained little. [Comparison](../artifacts/audits/binary-release-20261226/d6-d7-d8-ensemble-comparison.json) |
| D9 | Frozen DINOv2 Small probes scored 85.40% with default crop and 84.49% with full-frame resizing. They were not matched full-backbone fine-tunes. [Runbook](BINARY_D8_D9_RUNBOOK.md) |
| D10 | Global plus patch MIL failed specificity, grade 1 and AUC gates. Stop MIL. Global512's small frozen-head comparison against D6 was inconclusive. [Runbook](BINARY_D10_RUNBOOK.md) |
| D11 | The matched one-epoch 384/512 fine-tunes are already complete. At calibration-selected thresholds full-development accuracy was 91.60%/91.20%, AUC 0.95615/0.95207. [D11 evidence](BINARY_D11_RUNBOOK.md) |

Earlier ordinal objectives computed cumulative probabilities from a five-way softmax. Those probabilities are monotone by construction. The binary runs use a single logit. No dedicated four-threshold trainable monotonic head was found in the saved prior runners or reviewed runbooks. D12 is the first such candidate in this project review.

## Promotion rules and D11 result

The [configuration](../configs/retina_d11_d12.json) fixes 95% calibration specificity, 1,000 paired known-group bootstrap draws and the gates. The [D11 versus 384](../artifacts/audits/binary-boundary-20261226/d11-vs-384.json) and [D11 versus D6](../artifacts/audits/binary-boundary-20261226/d11-vs-D6.json) reviews apply these newly specified gates retrospectively.

The separate 3,342 calibration / 3,274 check group partition sets each model's operating threshold on calibration. For descriptive matched specificity, each check threshold is re-estimated at 95% specificity and re-estimated within each paired bootstrap draw. This uses check labels and cannot define a deployment threshold. Promotion requires at least +2 pp grade 2 recall at matched specificity, a strictly positive lower 95% interval, nonnegative AUC delta with interval lower bound ≥−0.005, no more than 1 pp specificity loss, no more than 2 pp grade 1 FPR increase, and no increase in total errors at calibration-selected thresholds.

At matched check specificity of 95.03%, fine512 detected 460/615 grade 2 cases versus 471/615 for fine384. The difference was −1.79 pp with a paired interval of −5.69 to +2.64 pp. AUC difference was −0.00226 with interval −0.00806 to +0.00346. At calibration-selected thresholds, fine512 introduced 75 and corrected 60 errors versus fine384, giving 293 versus 278 errors. The gates failed. Against D6 it made 293 versus 275 errors. The reused development data and fixed group definitions limit confidence.

## Priorities

1. Review a blinded, source-stratified sample of grade 1/2 disagreements and controls with qualified graders. Verify MMRDR per-image annotations and grading conventions. Keep original labels and record adjudication separately.
2. If resources permit, manually run the bounded D12 pilot against the matched binary fine384 control. The head constrains logits for ≥1, ≥2, ≥3 and ≥4 to be nonincreasing. Its ≥2 logit starts from D6; weighted cumulative BCE adds auxiliary supervision. It changes both head and loss, so any gain cannot be attributed to monotonicity alone.
3. Apply the same gates to D12 versus fine384 and D6. A pass permits independent research review, followed by a second seed and source-independent validation. A fail keeps D6 provisional. Do not expand training or unlock the test automatically.

## Hardware and limitations

The [smoke report](../artifacts/audits/binary-boundary-20261226/smoke.json) measured disposable 32-image probes on the GTX 1650. Batch 2 FP32 peak allocated memory was 117 MiB for D11 384, 168 MiB for D11 512 and 117 MiB for D12 384. Estimated training-only pilot times were 73, 77 and 77 seconds respectively. Short probes exclude validation, startup and checkpoint I/O. Earlier completed D11 wall times including validation were 97 and 112 seconds. GPU driver and reserved memory are additional.

The pilot uses 2,049 source-selected training rows, and the matched control uses the same rows, seed, optimizer and update schedule. Unknown patient links, source overlap, repeated development selection and nonclinical quality proxies remain limitations. No locked-test data was used for this review. See the [manual runbook](BOUNDARY_D11_D12_RUNBOOK.md).
