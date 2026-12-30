# Algonova demo data readiness · 2026-12-29

## Decision

**Conditional GO** for a private research demonstration using the staged
25-image development pack, subject to display permission. **NO-GO** for
claiming independent performance. No new independent cohort has been
verified or evaluated. No model training or inference was run for this audit.

## Three sets

| Set | Status | Evidence |
| --- | --- | --- |
| Historical development | Ready for explanation | 6,616 reused development images, pinned binary-v2 manifest |
| Independent evaluation | Pending | No verified unused source; IDRiD is the first candidate |
| Live demo | Staged privately | 25 reused development images, 5 per original grade, seed 42 |

The demo is deliberately balanced. Its results cannot estimate population
accuracy. Selection used reference grades and a deterministic seeded ranking
of manifest paths. The selection script never opens predictions. It verifies
file hashes and avoids repeated known source-scoped groups and exact hashes.
Unknown patient links and near-duplicates may remain. The sample is not
source-balanced. Display rights have **not** been established for the pack.
Obtain permission for the intended audience before showing images or recording
them. Do not publish or redistribute the pack.

Private location

`%LOCALAPPDATA%\QuasarixRetina\demo-packs\algonova-v1-seed42`

The folder contains `images/`, `labels.csv` and `selection_private.json`.
The selection audit stays local. No patient identifiers or image paths are
included in the aggregate report. The 25 files total about 1.41 MiB.

## Exposure reconciliation

The pinned train/validation manifest contains 56,676 training and 6,616
development rows. Its recorded reserved count is 6,615. The source-accounting
record includes APTOS, EyePACS and cropped/derived aliases, MMRDR CFP, DDR
official training and DeepDRiD regular training. None of the three proposed
new sources appears by name. Aliases and unknown provenance can conceal overlap.

The [aggregate audit](evidence/algonova-exposure-20261229-v2.json) records source
counts, hashes and 32 saved configuration/status/metrics metadata records.
Of those records, 27 explicitly report `test_evaluated=false` and five have no
such flag. These are metadata records, not 32 independent experiments.
Missing flags cannot establish non-exposure.

A fresh name-only scan of the local Downloads/Diabetes tree found six
Messidor-named metadata files and no IDRiD- or mBRSET-named entries. Test and
holdout directory names were skipped. This scan cannot identify anonymous
archives or establish image provenance.

Earlier APTOS and combined five-grade experiments reported internal test
results in the [project journey](PROJECT_JOURNEY.md). Earlier Phase 3
standardized the full split, including the then-reserved images. The binary-v2
record reports no test evaluation, and subsequent binary reports describe
development-only work. This does not establish that every current reserved
image was never involved in an earlier, differently split experiment.
No locked rows, images or predictions were opened in this audit. A definitive
cross-version patient/image reconciliation is still outstanding. Keep the
6,615-row test locked pending an explicit decision.

The [data audit](DATA_AUDIT_REPORT.md) documents incomplete patient IDs,
heuristic duplicate screening and 3,749 train-only additions without the
Phase 2 group joins. Earlier source overlap remains a concern.

## Candidate acquisition

1. **IDRiD** is the first candidate. The [dataset paper](https://www.mdpi.com/2306-5729/3/3/25)
   describes 516 graded images, 413/103 official partitions and CC BY 4.0.
   Obtain the disease-grading images and grade CSVs from the
   [official challenge](https://idrid.grand-challenge.org/) or
   [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid).
   The challenge and DataPort pages could not be opened by the browser tool
   during this review. Verify current access and attribution terms on download.
   A complete local release was not confirmed.
2. **Messidor-2** has 1,748 images and paired examinations according to
   [ADCIS](https://www.adcis.net/en/third-party/messidor2/). Its image terms
   prohibit redistribution and unauthorized commercial use. The
   [Google Brain grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades)
   are separate. Local copies of the grade CSV were previously found, but
   matching images were not confirmed. Check overlap with Messidor-derived
   sources and obtain permission for any display.
3. **mBRSET** contains 5,164 images from 1,291 patients according to
   [PhysioNet](https://physionet.org/content/mbrset/1.0/). Access requires
   credentialing, training and a signed data use agreement. It is a later
   option. Check the grading fields and eligibility before counting images.

## Independent intake gates

1. Record the official release, terms, attribution, image/grade join and
   permitted research and presentation uses. Keep ungradable and missing
   labels in an exclusion log.
2. Check exact hashes and verified near-duplicate candidates against all
   accessible historical training, validation and pilot manifests. Include
   aliases and original image lineage. Resolve patient groups where available.
3. Reconcile earlier test exposure from saved audit metadata and owner records.
   The current locked test is excluded from this work. If overlap with it cannot
   be checked without opening it, record the uncertainty and do not certify
   independence. Seek explicit authorization before any locked-test access.
4. Freeze the eligible list, exclusions, source-specific grading crosswalk and
   evaluation protocol before inference. Report all eligible rows and coverage.
   If provenance remains uncertain, label the result exploratory.
5. Evaluate D6-B1 at 0.50 with the existing frozen preprocessing. Report
   confusion counts, accuracy, sensitivity, specificity, ROC-AUC, grade/source
   breakdown and known-patient-group intervals where possible. Do not tune on
   this cohort. Fewer than 500 eligible IDRiD images may remain after review.

The [local evaluation CLI](../scripts/evaluate_quasarix_dataset.py) can score
an authorized, non-test candidate CSV after these gates. It does not certify
independence. No candidate evaluation was launched here.

## Run the private demo

Start `scripts/start_quasarix.ps1` and open http://127.0.0.1:8000. In Batch
evaluation select the pack's `images` folder, then select its `labels.csv`.
The CSV paths start with `images/`, matching the selected folder. Choose
Reused development, confirm permission only when established, review preflight
and select Confirm and analyze. Inspect a confusion cell and export the report.

For the narrative, open Development evidence first. D6's reused 6,616-image
snapshot has 91.67% accuracy, 78.69% sensitivity and 95.91% specificity.
The matrix contains 347 false negatives, including 315 grade 2 misses. Show
the actual error explorer only when the audience is authorized to view those
images. Otherwise use the aggregate matrix and the bundled permission-cleared
illustration for the live studio. The binary score is uncalibrated and is not
a diagnosis.

## Reproduce the audit

```powershell
& .\.venv-gpu\Scripts\python.exe -m scripts.prepare_algonova_demo_pack --seed 42 --output "$env:LOCALAPPDATA\QuasarixRetina\demo-packs\algonova-recheck"
& .\.venv-gpu\Scripts\python.exe -m scripts.audit_algonova_exposure `
  --pack "$env:LOCALAPPDATA\QuasarixRetina\demo-packs\algonova-recheck" `
  --scan-downloads "$env:USERPROFILE\Downloads\Diabetes" `
  --output "$env:TEMP\algonova-exposure-recheck.json"
```

Both commands refuse to overwrite existing output. Keep the pack outside
synced or public folders.
