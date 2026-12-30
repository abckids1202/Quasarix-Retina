# Quasarix Retina · V1 case study

## Brief

Build a local research workstation that makes a frozen retinal image classifier and its errors inspectable. The audience is a technical reviewer evaluating the engineering and research process. The product has no diagnostic or clinical screening claim.

## Design

The V1 interface uses warm ivory, terracotta, quiet borders and serif headings. A compact sidebar keeps workflows close. The overview leads with the frozen model, the reused-development metrics and the interactive confusion matrix. Selecting any matrix cell opens its actual matching cases. Grade-level agreement and source distribution make the limitations visible.

[Before](screenshots/quasarix-v1/before-overview.png) · [After at 1440 px](screenshots/quasarix-v1/after-overview-1440.png) · [After at 1920 px](screenshots/quasarix-v1/after-overview-1920.png)

## Engineering

React and Vite serve a local interface backed by FastAPI and ONNX Runtime. The service checks the D6 model hash, validates image and label inputs, strips image metadata from stored copies and saves run state locally. The preflight reports rejected and unmatched inputs. Exports retain the model, preprocessing, threshold and dataset identifiers.

The development explorer reads checksum-pinned predictions and references. It does not open the locked test. Source and grade filters, raw score ranges and image previews support error investigation. The chart data and comparison registry are derived from saved artifacts. The registry records source artifact hashes and the same development manifest, with different training budgets clearly noted.

## Evidence and decisions

The reused 6,616-image development cohort produced 91.67% accuracy, 78.69% sensitivity, 95.91% specificity and 0.9563 ROC-AUC. The confusion matrix contains 4,784 true negatives, 204 false positives, 347 false negatives and 1,281 true positives. Grade 2 contributed 315 misses and grade 1 contributed 126 false positives.

A separate QA batch of 10 real, previously used development images covered all five grades. Its scores matched the saved predictions exactly. This small, deliberately selected batch verifies the pipeline and cannot estimate generalization. The private images and case identifiers are excluded from portfolio materials.

The recorded D6 candidate remains frozen. D7 and D8 trade specificity for sensitivity, while D12 and the boundary experiments did not meet their promotion criteria. See the original [evaluation history](EVALUATION_REPORT.md) for protocols and paired comparisons.

## Deliverables

- [Development evidence](screenshots/quasarix-v1/development-evidence.png)
- [Synthetic labeled batch results](screenshots/quasarix-v1/synthetic-batch-results.png)
- [QA and release decision](QA_REPORT.md)
- [Local runbook](QUASARIX_RUNBOOK.md)
- [Captioned demo recording](videos/quasarix-v1-demo.webm), 1280 × 800, no audio

The recorded illustration is the public-domain [National Eye Institute, NIH EDA06 photograph](https://commons.wikimedia.org/wiki/File:Fundus_photograph-normal_retina_EDA06.JPG). The bundled version is cropped, contrast adjusted, resized and converted to PNG. The video uses synthetic labels for the batch workflow.

## Limits

Development results were used in model selection. Known DDR/MMRDR overlap and label disagreements need review. Patient independence, clinical gradability and an independent external cohort remain unverified. Raw scores are uncalibrated. The local tool has no live camera integration and must not be used for clinical decisions.

**Decision** Conditional GO for a private research portfolio demonstration. NO-GO for clinical use or a public deployment handling real patient data.

## Final refinement · 2026-12-29

The final sprint retained the existing scientific editorial design and added
the missing evidence workflows. The signature journey opens the D6 confusion
matrix, selects false negatives, filters grade 2, inspects an actual local
case and exports the 315 matching rows. Screenshots and the recording redact
private development images.

Dataset Explorer summarizes the pinned train/development manifest. Threshold
trade-offs and class score distributions are computed from saved scores.
Reports and history expose reproducible exports and explicit recovery for
stopped jobs. The model and historical experiments remain intact.

[Baseline](screenshots/quasarix-v1/after-overview-1440.png) ·
[Final overview](screenshots/quasarix-final/after-overview-1440.png) ·
[Error explorer](screenshots/quasarix-final/error-explorer.png) ·
[Dataset explorer](screenshots/quasarix-final/dataset-explorer.png) ·
[Final recording](videos/quasarix-final-demo.webm)

The real labeled browser batch used 10 previously used development images
and reproduced saved scores within 0.0001. This is a pipeline check.
The [QA report](QA_REPORT.md) records limitations and the conditional private
research GO decision. Clinical and public patient-data use remain NO-GO.

## AI That Can Be Audited · 2026-12-30

The central demonstration opens the Evidence Passport, shows the reused
development cohort and its 91.67% accuracy alongside 347 false negatives,
then opens the matching cases and exports the report. The threshold explorer
shows how sensitivity and specificity change on those same saved scores.
These results describe development evidence and cannot establish independent
clinical performance.

Use the [overview screenshot](screenshots/quasarix-passport/after-overview-1440.png)
and [release report](QUASARIX_AUDITABLE_RELEASE_20261230.md). Show private
images only after obtaining permission for the intended audience. Bundled
attributed illustrations are available for the image studio.
