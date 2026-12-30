# D10 global-local retinal MIL

## Scope and decision

The target remains source grade 0–1 versus 2–4. The model cannot diagnose diabetes or establish that an eye is healthy. The [published MIL study](https://www.nature.com/articles/s41598-021-93632-8) motivates patch aggregation. This implementation is a separate global-local experiment and does not reproduce that study.

**D10-B completed with NO-GO for scaling or D10-C.** D6 remains the provisional baseline. No locked-test images or predictions were used in these experiments. The pilot results appear below.

## Audit and provenance

The [native header and D6 source-by-grade error audit](../artifacts/audits/binary-d10-20261226/native-audit.json) covers the 56,676 training and 6,616 development rows. There were 33,064 and 4,215 headers with both edges at least 768 pixels. A further 16,717 and 2,026 were smaller. Headers were unavailable for 3,146 and 375 rows, and 3,749 train-only additions lacked a lineage join. Header dimensions alone cannot establish optical detail or rule out prior upscaling.

The [alternate-source audit](../artifacts/audits/binary-d10-20261226/alternate-source-candidates.json) found 10,557 train and 1,293 development EyePACS rows below 768 pixels with a larger linked `EyePACS_cropped` candidate. The linked file may itself have been resized. No replacements or label changes were made. The first exploratory plan included derived sources, so the final primary-source plan excludes cropped and alias sources. It has 3,001 train and 1,200 development rows before crop checks. It is dominated by MMRDR CFP and APTOS, with only a few EyePACS training rows and none in development. This is a serious generalization limitation.

The existing Phase 3 cache was produced by JPEG draft decoding where supported, fundus bounding-box cropping, square padding, local contrast adjustment and JPEG quality 92 at 512 pixels. D6 uses a bilinear 384-pixel resize of that cache and ImageNet normalization. D10 local views reopen the reviewed source file, verify its SHA-256, apply EXIF orientation, crop the fundus, require a crop at least 768 pixels on both axes, resize/pad to 768 and apply the analogous contrast adjustment. Four non-overlapping 384-pixel quadrants are encoded. The global 384 and 512 views use the existing cache. This avoids upscaling a small crop, although upstream resampling and image quality remain unknown.

Known groups are kept together in each sampled split. Source-grade stratification is approximate and only eligible group members are included. Missing originals, unknown patient links, inherited annotations and possible source overlap remain unresolved. Raw paths and per-image features stay in `%LOCALAPPDATA%\RetinaBench`, outside the public reports.

## D10-A resolution comparison

The optional one-epoch 384 and 512 fine-tunes start from the same D6 checkpoint, train the final two blocks and classifier, and use the same fixed group sample, seed, batch 2 and accumulation 4. Both use the standardized cache. The [resolution comparison](../artifacts/audits/binary-d10-20261226/resolution-comparison.json) and [descriptive matched-specificity report](../artifacts/audits/binary-d10-20261226/resolution-matched-specificity.json) refer to the earlier exploratory plan, which included derived sources. The [primary-source benchmark](../artifacts/audits/binary-d10-20261226/resolution-benchmark-primary.json) records the later feasibility check. No D10-C fine-tune has been authorized.

The primary-source A run completed on 513 training and 255 development images. Full-development AUC was 0.9637 at 384 and 0.9532 at 512. On the 130-row check partition, calibration-only thresholds gave grade 2 recall of 19/28 and 17/28, with specificity of 93.10% and 96.55%. The paired grade 2 difference interval was -17.40 to 0.00 percentage points. At descriptively matched 95.40% check specificity, the counts were 16/28 and 19/28. Those thresholds use check labels and are unsuitable for deployment. The small sample and differing operating points leave the result inconclusive. The 512 run does not justify scaling on its own.

[Primary metrics and checkpoint hashes](../artifacts/audits/binary-d10-20261226/resolution-metrics-primary.json), [calibration-only comparison](../artifacts/audits/binary-d10-20261226/resolution-comparison-primary.json), and [descriptive matched comparison](../artifacts/audits/binary-d10-20261226/resolution-matched-primary.json) preserve the results. The checkpoints are `%LOCALAPPDATA%\RetinaBench\d10a-primary-384-v2\latest.pt` and `d10a-primary-512-v2\latest.pt`.

## D10-B manual launch

Run these commands from PowerShell. The first command only reports status. The second starts feature extraction and may take tens of minutes. Run the third only after extraction completes. Repeating extraction resumes from the last saved 16-row boundary. Keep the same script, plan, output and checkpoint. Do not run a second copy against the same output.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d10.ps1 -Stage Status
```

```powershell
.\scripts\run_retina_d10.ps1 -Stage Extract
```

```powershell
.\scripts\run_retina_d10.ps1 -Stage Train
```

The launcher checks the matching [cache verification](../artifacts/audits/binary-d10-20261226/cache-primary-verification.json) and [batch-one benchmark](../artifacts/audits/binary-d10-20261226/benchmark-primary.json). The 12-image benchmark measured 0.254 seconds per image and 71 MiB peak allocated on the GTX 1650. It projected about 18 minutes for 4,201 rows and 123 MiB of float32 features, excluding head training and evaluation. Actual decode time, storage speed and failures may vary. The [resolution benchmark](../artifacts/audits/binary-d10-20261226/resolution-benchmark-primary.json) measured 115 and 168 MiB peak allocated for 384 and 512 fine-tuning at batch 2. Its short unaugmented probe estimated 25 seconds of training per 513-image epoch, excluding startup, augmentation, validation and checkpoint I/O. Allocated memory excludes driver and reserved memory. Extraction checks the original and cache hashes. A changed or unreadable original stops the run. Too-small fundus crops exclude the entire known group and are counted in `complete.json`. The run stops if fewer than 2,000 train or 1,000 development rows remain.

The frozen D6 encoder produces `global384`, four local features and `global512`. Three heads use the same rows, seed, optimizer and 20 fixed epochs. The global-only controls use a small MLP. MIL uses learned attention pooling and one whole-image binary loss. Individual patches never receive the image label. The D6 saved predictions are an additional reference. The 512 frozen-feature head is distinct from the D10-A fine-tune.

Results and `heads.pt` are written to `%LOCALAPPDATA%\RetinaBench\d10-b-pilot-primary-v2`. The feature cache and resumable progress are in `d10-b-features-primary-v2`. `report.json` contains raw counts, source-grade counts, accuracy, balanced accuracy, ROC-AUC, grade 1 false positives, grade 2 recall and paired known-group bootstrap intervals. The check partition is shared by every model. Thresholds are selected on a separate known-group calibration partition for 95% specificity. Observed check specificity may differ. The additional descriptive matched-specificity metrics use check labels and cannot be deployed as thresholds.

## Promotion rules

The pilot reports `GO_FOR_REVIEW` only if MIL improves grade 2 recall by at least 2 percentage points over the matched 384 global head, its paired 95% lower bound is above zero, check specificity drops by at most 1 point, grade 1 false-positive rate rises by at most 2 points, and AUC does not fall. Grade 2 recall and AUC must also meet the D6 reference. Otherwise it reports `NO_GO`. These are exploratory engineering gates chosen for this pilot. A positive result requires review of source-specific errors and data provenance before proposing D10-C.

The bootstrap fixes calibration thresholds and omits uncertainty from threshold selection, prior model selection and unknown patient links. The development set was previously used for selection. The direct-source subset is highly selected and cannot establish clinical performance. Attention weights are not validated lesion annotations.

The initial audit read non-label lineage metadata from the combined Parquet file, which also contains locked-test entries. Only train/development rows were used for image inspection and experiments. No locked-test images, labels or predictions were evaluated. The audit and planning code now filter the lineage read to train/development rows.

## Reproduction and recovery

Existing audit files and plans should be reused. To recreate in a separate version, use `scripts/audit_retina_d10.py` for headers and D6 errors, `scripts/audit_retina_d10_alternates.py` for linked candidates, `scripts/run_retina_d10.py plan --primary-only` for the cohort, and `scripts/verify_retina_d10_cache.py` for cache checks. Each script accepts `--help`. Choose new output paths to preserve previous results. The first exploratory plan and checkpoints remain under `d10-plan-v1`, `d10a-plan-v1` and `d10a-resolution-{384,512}-v1` in the local data directory.

For a completed pilot, review `report.json` before considering a new fine-tune. D10-C would unfreeze only the final encoder blocks with a lower learning rate and matched global control. That stage has not been launched. Keep the internal test locked and seek independent, appropriately licensed validation before any clinical claim.

## 2026-12-26 · D10-B results

All 3,001 training and 1,200 development rows were retained. The shared development split contained 593 calibration and 607 check rows. At calibration-selected thresholds targeting 95% specificity, the check results were as follows.

| Model | Accuracy | Specificity | Grade 2 detected | Grade 1 false positives | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global 384 | 87.48% | 97.01% | 74/134 | 11/66 | 0.9700 |
| MIL | 88.96% | 95.52% | 88/134 | 17/66 | 0.9660 |
| Global 512 | 89.13% | 95.52% | 87/134 | 14/66 | 0.9649 |
| D6 | 88.30% | 96.52% | 80/134 | 14/66 | 0.9632 |

MIL improved grade 2 recall by 10.45 percentage points against global 384 at these operating points. Its paired 95% interval was +4.41 to +16.92 points. Check specificity fell by 1.49 points, grade 1 false-positive rate rose by 9.09 points, and AUC fell by 0.0040. Three promotion gates failed.

At descriptively matched 95.02% check specificity, grade 2 detection was 95/134 for global 384, 91/134 for MIL, 98/134 for global 512 and 90/134 for D6. These thresholds used check labels and are unsuitable for deployment. The apparent MIL gain at calibration-selected thresholds did not persist against global 384 at matched check specificity.

The [saved aggregate report](../artifacts/audits/binary-d10-20261226/pilot-primary-report.json) contains all gates, counts, source-grade breakdowns and paired intervals. The feature cache and heads remain in the local directories listed above. The report SHA-256 is `26c54341459b70f001d987f911343164a4c312512fed43c25320d2a13d3ea454` and the heads SHA-256 is `24979a273ce0793dbed12cc32c9bb65a2a3bc55cb69a6cc650a123fec51480c3`.

Keep D6 provisional. The next useful work is a blinded review of grade 1/2 disagreements and an independent source evaluation with verified labels. The global 512 head is an exploratory comparator worth reviewing, but its check results do not authorize deployment or a full fine-tune. No D10-C or locked-test inference was performed.

D10-C remains NO-GO. The subsequent [D11 resolution pilot](BINARY_D11_RUNBOOK.md) also returned NO-GO for scaling.
