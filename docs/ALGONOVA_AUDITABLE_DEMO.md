# Algonova demo · AI That Can Be Audited

## Safe presentation path

1. Open http://127.0.0.1:8000 and show the Evidence Passport. Identify D6-B1,
   threshold 0.50 and the reused-development role.
2. Point to 91.67% accuracy and 347 false negatives. Explain that 315 of those
   misses are reference grade 2. The binary target groups grades 0–1 and 2–4.
3. Open Development evidence, then the threshold trade-offs. Move the
   exploratory slider and explain the sensitivity/specificity trade-off.
   The frozen threshold remains 0.50.
4. Open the error explorer and filter to grade 2 misses. Display aggregate
   counts. Show individual development images only if permission covers the
   audience and recording. Otherwise keep image previews out of frame.
5. Export the development HTML report. Close with the independent-evaluation
   limitation and the research-only scope.

For a live inference example, select a bundled illustration in Image Studio.
Keep its attribution and license visible. These illustrations have no verified
numeric reference grades. Do not describe them as a labeled benchmark.

## Optional private labeled pack

The exact staged files are under
`%LOCALAPPDATA%\QuasarixRetina\demo-packs\algonova-v1-seed42` with
`images/` and `labels.csv`. The selection audit is private. Run
`python -m scripts.verify_quasarix_demo_pack` using the project environment
to check the hashes and five-per-grade balance. Obtain display and recording
permission before showing any of these files.

In Batch evaluation select the images folder and labels CSV, choose Reused
development, confirm permission, review preflight and analyze. The balanced
pack demonstrates the workflow and cannot estimate population performance.
Export the report only to an authorized local destination.

## Independent evaluation

No independent cohort has been verified. The 6,615 reserved rows remain locked.
Do not claim clinical approval, screening performance or diagnosis.
