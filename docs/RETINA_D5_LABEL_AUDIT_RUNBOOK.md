# D5 label audit and targeted training

## Scope

D5 investigates label consistency, domain shift and a modest loss change. The primary task remains five-grade DR classification. It is research-only. No original labels were changed and no held-out test images were scored.

## Audit findings

Two frozen D3 models, trained on D1 without FDR26, scored the 1,740 screened FDR26 training candidates. Their mean logits agreed with the source labels on 31.61% of these images. Source-label agreement by grade 0–4 was 97.68%, 2.43%, 18.27%, 3.44% and 45.88%. The sample was selected through conservative duplicate screening. It is not a representative estimate of FDR26 performance or label accuracy.

The ensemble flagged 705 disagreements using a prespecified model confidence of at least 0.8 and a probability margin of at least 0.35. These are review priorities. They may reflect domain shift, model errors, differences in grading or label problems. No model prediction was substituted for a source label. A grade-matched, five-fold image-domain classifier on 500 D1 validation and 500 FDR images obtained AUC 0.9945 and balanced accuracy 96.3%. This measures separability of these samples, with unknown FDR patient grouping.

The D1 train-only exact-byte audit found 52,927 distinct raw hashes and zero conflicting groups in the indexed portion. Another 3,749 DDR and DeepDRiD rows were outside that raw index. This check cannot detect re-encoded duplicates or verify medical labels.

The D3 A/B ensemble and a small logit-offset grid were compared on a group-separated validation check partition. The adjusted ensemble reached 81.02% accuracy, 0.8132 QWK and 62.96% macro F1 versus D3 B at 80.86%, 0.8151 and 63.29%. The paired group-bootstrap accuracy-difference interval was -0.31 to +0.66 percentage points. Checkpoints had already been selected on the full validation set, so the check partition is exploratory.

The secondary grade >=2 endpoint scored 84.01% accuracy, 89.33% sensitivity and 82.27% specificity on the check partition. The threshold was selected on the tune partition. This endpoint omits macular edema and is not a clinical screening validation.

Reports are in [the D5 audit folder](../artifacts/audits/d5-label-audit-20261224/), [domain report](../artifacts/audits/fdr-domain-shift-20261224.json) and [training-label report](../artifacts/audits/d5-label-consistency-20261224.json).

## Blinded review

The local sample contains 705 flagged cases and 100 randomly sampled unflagged controls, shuffled and blinded. A qualified retinal grader should review original-resolution images independently using the agreed grading protocol. The interface hides the source and model labels. It records a separate pseudonymous review file and never changes the source manifest. Use a second independent grader and adjudicate disagreements before considering any label changes. An ungradable image can be marked explicitly.

From the project root, start the local-only interface

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
& $Py .\scripts\serve_retina_blind_review.py `
  --sample "$Base\d5-label-audit\fdr_blind_sample.csv" `
  --screen .\artifacts\audits\new-retina-intake-20261224\fdr26-screen\screened_candidates.csv `
  --raw-root "$env:USERPROFILE\Downloads\Diabetes\Fundus_FDR26\images" `
  --reviews "$Base\d5-reviews" --reviewer-id grader1
```

Open the printed loopback address. Use a distinct pseudonymous reviewer ID for the second grader. Keep review files private. Stop the server with Ctrl+C. The sample is intentionally enriched for disagreements and cannot estimate population label-error rates without a sampling-weighted design. The interface passed a synthetic save and invalid-token test.

## D5 training

The controlled D5 WCE trial uses D1, the same D2 initialization, EfficientNet-B0, 384 pixels, seed 42, and the D3 B optimizer schedule. It changes cross-entropy to use quarter-power inverse-frequency weights, normalized to a mean weight of one. FDR is excluded from this trial because of the observed transfer gap. Validation is unchanged and the test split stays locked.

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d5.ps1 -CheckOnly
.\scripts\run_retina_d5.ps1 -Epochs 1 -MicroBatch 2 -Workers 1
```

Rerun the same command to resume an interrupted trial. Output is in `%LOCALAPPDATA%\RetinaBench\d5-wce-e1-m2-seed42`. Compare accuracy, QWK, macro F1 and all grade recalls with D3 B. A one-epoch result is exploratory.

## 2026-12-25 · Completed results

| Validation metric | D3 B | D5 weighted CE | D6 source-weighted CE |
| --- | ---: | ---: | ---: |
| Accuracy | 80.55% | 79.08% | 80.55% |
| QWK | 0.8072 | 0.8031 | 0.8064 |
| Macro F1 | 62.42% | 61.70% | 62.58% |
| Grade 1 recall | 43.01% | 46.37% | 43.01% |
| Grade 3 recall | 35.89% | 39.92% | 35.89% |

D5 improved grade 1 and 3 recall at a cost to overall accuracy and macro F1. Its paired group-bootstrap accuracy difference versus D3 B was -1.47 percentage points with an approximate 95% interval of -1.89 to -1.05 points. The run resumed from the 52,000-image checkpoint after the process stopped.

D6 weighted cross-entropy by source family with a capped quarter-power inverse-frequency rule. It grouped inherited APTOS and EyePACS records with their documented source families, and left the underlying rows unchanged. D6 tied D3 B on accuracy. Its accuracy-difference interval was -0.15 to +0.17 points. Its slight macro F1 gain does not establish a robust improvement. Both trials used the same frozen initialization and one epoch. Reused validation and one seed limit conclusions.

The fixed mild color-normalization diagnostic used reference statistics from 1,000 D1 training images. On the validation check, D3 B accuracy moved from 80.86% to 80.59%. On screened FDR images it moved from 31.49% to 31.95%. This does not justify adopting the transform. See [color results](../artifacts/audits/d5-label-audit-20261224/color-transfer.json), [D5 comparison](../artifacts/audits/d5-label-audit-20261224/d5-trial-comparison.json) and [D6 comparison](../artifacts/audits/d5-label-audit-20261224/d6-trial-comparison.json).

The D6 checkpoint is `%LOCALAPPDATA%\RetinaBench\d6-swce-e1-m2-seed42\best_qwk.pt`, SHA-256 `4eee49b05c8d8c15f7c40ab49ce65217876cdf492cb71219cf814d1acb644e35`. To reproduce or resume D6, use `.\scripts\run_retina_d6.ps1 -Epochs 1 -MicroBatch 2 -Workers 1`.

Keep D3 B as the baseline. Seek independent qualified grading of the blinded sample and a patient-independent external cohort before making clinical claims. A future domain-generalization experiment should predefine a source-held-out evaluation with an initialization that has not seen that source. FDR model disagreement cannot establish which source labels are correct.

Background on the methods is available in [confident learning](https://arxiv.org/abs/1911.00068) and [retinal grader adjudication](https://pmc.ncbi.nlm.nih.gov/articles/PMC6922270/).
