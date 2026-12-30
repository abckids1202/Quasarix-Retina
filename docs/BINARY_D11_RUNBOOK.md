# D11 · Global 512 resolution pilot

**Decision: NO-GO for scaling.** D6 remains the provisional research baseline. D10 MIL remains stopped. The D11 pilot is complete and no locked-test evaluation was performed.

## Evidence and scope

The binary target is source grades 0–1 versus 2–4. It does not diagnose diabetes or establish clinical readiness. The [audit](../artifacts/audits/binary-d11-20261226/analysis.json) contains native header counts by split, source and grade, direct global512 versus D6 paired intervals, and the MMRDR quality review. Header size is only a candidate for native detail. Upstream resizing and optical quality cannot be ruled out by dimensions or file hashes.

Among direct-source candidates with both header dimensions at least 512, training counts were APTOS 2,724/2,762, EyePACS 19,967/19,987 and MMRDR CFP 8,794/8,794. Development counts were 318/320, 2,509/2,509 and 1,117/1,117 respectively. Derived sources and missing lineage are reported separately. All 1,437 APTOS/MMRDR development raw files and standardized caches matched their recorded SHA-256 values. No labels were changed.

The D10 frozen global512 comparison used 593 calibration and 607 check images. At independently calibrated thresholds targeting 95% specificity, global512 detected 87/134 grade 2 images versus D6 80/134. The paired 95% interval for the difference was −1.42 to +12.23 percentage points. Check specificity was 95.52% versus 96.52%. The AUC difference interval was −0.00681 to +0.00990. The source-selected cohort does not represent the whole dataset. These weak results justified a bounded exploratory comparison, not a rollout.

At D6 threshold 0.5 on full development, MMRDR missed 49/199 grade 2 cases and APTOS missed 8/91. The earlier D10 check used a different subset and calibration threshold and reported 46/99 and 8/35. Median MMRDR raw sharpness and brightness proxies were similar for correct and missed grade 2 cases. These proxies cannot establish clinical quality or label correctness. Review grading conventions, acquisition differences and case mix with qualified reviewers before changing labels.

## Completed controlled pilot

Both sizes started from the same SHA-pinned D6 checkpoint. Each trained the last two feature blocks and classifier for one pass over the same 2,049 group-sampled direct-source training images, with batch 2, accumulation 4, seed 42, FP32, AdamW and learning rates 1e-4 for the head and 1e-5 for the blocks. The full 6,616 development rows were scored. Separate group-hashed calibration and check partitions contained 3,342 and 3,274 rows. Thresholds were selected only on calibration. The sample is source-selected and small, and both fine-tunes reuse D6 training data.

| Full development, calibration-selected threshold | D6 | Fine 384 | Fine 512 |
| --- | --- | --- | --- |
| Accuracy | 91.70% | 91.60% | 91.20% |
| Sensitivity | 80.47% | 79.98% | 77.83% |
| Specificity | 95.37% | 95.39% | 95.57% |
| ROC-AUC | 0.95631 | 0.95615 | 0.95207 |
| Grade 2 detected | 812/1,103 | 808/1,103 | 783/1,103 |
| Grade 1 false positives | 141/565 | 148/565 | 144/565 |

Full development includes the calibration rows and is descriptive. On the separate check partition, fine512 detected 435/615 grade 2 cases versus 455/615 for fine384 and 458/615 for D6. The paired 95% interval for fine512 minus fine384 grade 2 recall was −6.31 to 0.00 pp. Its AUC was 0.95769 versus 0.95995 and 0.95974 respectively. The grade 2 gain and AUC promotion gates failed. Descriptively matching check specificity at 95.03% gave 460/615 versus 471/615 and 470/615. These check-label thresholds are not deployable.

[Paired comparison and gates](../artifacts/audits/binary-d11-20261226/fine-tune-comparison.json) and [full development metrics and hashes](../artifacts/audits/binary-d11-20261226/full-development-calibrated.json) preserve the results. The measured 384 and 512 pilot times including evaluation were 97 and 112 seconds. An earlier [GTX 1650 batch-two probe](../artifacts/audits/binary-d10-20261226/resolution-benchmark-primary.json) measured 115 and 168 MiB peak allocated, about 20 images/s for each size on 16 timed images. This short probe excludes validation and checkpoint I/O and does not measure total GPU memory. D11 wall times exclude preparation.

Checkpoints are `%LOCALAPPDATA%/RetinaBench/d11-fine-384-v1/latest.pt` and `d11-fine-512-v1/latest.pt`. D6 remains in `binary-d6-b1-e6-h1-m4-a4-p3-seed42/best_auc.pt`. D7 and D8 were preserved. Development scores and per-image plans remain in the local RetinaBench directory. Bootstrap intervals resample known groups with fixed thresholds and omit unknown patient links and experiment-selection uncertainty. No independent clinical validation has been established.

## PowerShell reproduction

These commands use new output names and do not overwrite the completed run. Preparation checks source and cache hashes. Training resumes from the matching `latest.pt` at an optimizer boundary if interrupted. Validation is rerun after resume. Do not run two processes against the same output. Training is optional and can take several minutes.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Man = Join-Path $Base 'binary-v2-manifests'
$Cache = Join-Path $Base 'd1-data\cache'
$Ckpt = Join-Path $Base 'binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt'
$D6 = Join-Path $Base 'binary-dev-eval-20261225-223737-043\predictions.csv'
$Plan = Join-Path $Base 'd11-plan-reproduction-v1'
$R384 = Join-Path $Base 'd11-fine-384-reproduction-v1'
$R512 = Join-Path $Base 'd11-fine-512-reproduction-v1'
& $Py scripts/run_retina_d11.py prepare --manifests $Man --index "$Base\d10-audit-v1\native-index.csv" --cache $Cache --output $Plan
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed.' }
& $Py -u scripts/run_retina_d11.py train --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $R384 --size 384
if ($LASTEXITCODE -ne 0) { throw '384 training stopped. Resume with the same command.' }
& $Py -u scripts/run_retina_d11.py train --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $R512 --size 512
if ($LASTEXITCODE -ne 0) { throw '512 training stopped. Resume with the same command.' }
& $Py scripts/run_retina_d11.py compare --manifests $Man --plan $Plan --d6 $D6 --run384 $R384 --run512 $R512 --report "$Base\d11-comparison-reproduction-v1.json"
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed.' }
```

The CPU-only summary exporter can then produce a new aggregate report using `scripts/summarize_retina_d11.py`. The original analysis uses the pinned D10 feature cache and heads, and can be reproduced with `scripts/analyze_retina_d11.py --help` for its required inputs. Keep per-image outputs private.
