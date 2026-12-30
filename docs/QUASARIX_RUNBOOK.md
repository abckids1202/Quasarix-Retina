# Quasarix Retina local workstation

## V1 portfolio workflow · 2026-12-28

Start with `.\scripts\start_quasarix.ps1` and open http://127.0.0.1:8000. The overview shows the pinned reused-development snapshot. Select any confusion cell to inspect matching cases. Development evidence contains the source, grade, score and calibration plots. Model lab compares saved experiments with the same development manifest and threshold.

For a local batch, select images or a folder and a CSV with `image_path,reference_grade` and optional `source_id,patient_group`. The paths must match the selected file paths exactly. Use de-identified, permission-cleared, non-test images only. Confirm preflight, run inference and open the results. CSV, JSON, metrics, manifest and printable HTML exports are available. Local run copies persist under `%LOCALAPPDATA%\QuasarixRetina\runs` unless `QUASARIX_DATA` is set. Delete a run from History when it is no longer needed.

Candidate external data is unverified until independently audited. Do not upload locked-test data. The software cannot establish patient independence or clinical gradability.

Recompute evidence and run QA using the commands in [QA_REPORT.md](QA_REPORT.md). The [case study](PORTFOLIO_CASE_STUDY.md) links the before/after screenshots and recorded walkthrough. The video is captioned visually and uses a bundled illustration and synthetic batch data.

Private research prototype. No clinical screening, diagnosis or live camera support. D6 predicts grades 0–1 versus 2–4, and its raw score is uncalibrated. Historical validation is reused and may contain cross-source overlap.

## Start on Windows

From the repository root, using the existing GPU environment

```powershell
& .\.venv-gpu\Scripts\python.exe -m pip install -r requirements-quasarix.txt
Push-Location workstation
npm ci
npm run build
Pop-Location
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\start_quasarix.ps1
```

Open http://127.0.0.1:8000 . Stop with Ctrl+C. The server binds to loopback. Installation requires internet; the built UI and ONNX inference run locally afterward. Node is needed to build the UI. Port 8000 is fixed for the local origin policy.

## Evaluate

Select Single image or Batch evaluation, choose authorized de-identified JPEG/PNG files, validate and confirm analysis. A folder selection uses browser-relative paths. Supply an optional UTF-8 CSV with columns `image_path,reference_grade,source_id,patient_group`. Paths must exactly match selected names. Grade must be 0–4 or blank. Only use a verified compatible grade scheme. Example values below are synthetic.

```csv
image_path,reference_grade,source_id,patient_group
images/case_001.jpg,0,example,p001
images/case_002.jpg,2,example,p002
```

Choose development for previously used data. Candidate external does not establish independence. The tool detects exact byte duplicates within the import only. It does not verify source permissions, patient independence, near duplicates, or retinal modality. Do not upload locked test data. The UI cannot identify locked data automatically. Labels are kept separate from model inference. Unknown grades do not contribute to metrics. Runs are stored under `%LOCALAPPDATA%\QuasarixRetina\runs` or the QUASARIX_DATA environment variable. Uploaded files are retained there for case inspection. Use an access-controlled, non-synced location. Export JSON contains case metadata and scores. Protect exports. No automatic deletion is performed.

## Evidence and limits

The model is the pinned mobile D6 ONNX with SHA-256 123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7. Historical D6 validation was 91.67% accuracy, 78.69% sensitivity, 95.91% specificity, AUC 0.9563 on 6,616 reused images. These are historical results and not the performance of a newly uploaded cohort. No locked test was used.

The implementation supports exact byte and decoded-pixel duplicate checks, a hash comparison against the pinned train/development manifest when available, bounded imports, local run history, cancellation, group bootstrap intervals when all groups are known, ROC curves and JSON/CSV/HTML export. Original image metadata is stripped from stored pixel copies. Independent provenance verification, near-duplicate auditing, full clinical gradability assessment and resuming interrupted jobs remain follow-up work. Interrupted jobs are marked on reopening. Large batch uploads are limited to 300 files, 10 MiB each and 150 MiB combined. Review data permissions before importing. Patient group identifiers must be unique across sources.


## Reproduce the pinned development benchmark

This command opens only the pinned validation images from the train/development
manifest. Use a new output directory. It performs inference, not training.

```powershell
$Run = Join-Path $env:LOCALAPPDATA 'QuasarixRetina\evidence\d6-development-new'
& .\.venv-gpu\Scripts\python.exe -u -m scripts.evaluate_quasarix_development --output $Run
```

The original aggregate report is in `docs/evidence/quasarix-development-20261227.json`.
To create an aggregate from a completed run, use
`python -m scripts.finalize_quasarix_evidence --run <run-directory>`.
This writes the named aggregate evidence file, so preserve it before replacing
it with a later run. Per-case predictions remain private.

## Run deletion

History offers a confirmation before deleting a run's generated local copies.
The original files are untouched. Running jobs must be cancelled first.
Unexpected files in a run directory prevent automated deletion. Uploaded
data and exports should be stored in an access-controlled, non-synced location.

## Larger authorized batches

The browser accepts up to 300 images. For a larger non-test cohort, use a local
CSV and image root. The command writes a new output directory and never changes
the source images. The confirmation flag is an operator assertion of permission
and non-test status. Verify both before running.

```powershell
$Out = Join-Path $env:LOCALAPPDATA 'QuasarixRetina\evidence\my-development-run'
& .\.venv-gpu\Scripts\python.exe -u -m scripts.evaluate_quasarix_dataset `
  --root 'C:\path\to\authorized-images' `
  --csv 'C:\path\to\labels.csv' `
  --output $Out --role development --confirm-authorized-non-test
```

The CSV uses the same columns as the browser import. An optional `split`
column must be blank, val, development, demo or candidate_external.
Test and unknown split values stop the command before images are opened.
An omitted split cannot establish independence. The report retains rejected
counts and records model, CSV and image hashes. Review source rights, grading
and patient overlap separately. The command does not validate those claims.

## Verification

Run `.\scripts\test_quasarix.ps1` from the repository root after installing
the workstation dependencies. The final local run passed five Python tests
and four browser tests. Browser QA blocks non-local requests. It requires an
installed Edge browser or a compatible Playwright Chromium installation.

Export options include per-case CSV, complete JSON, metrics JSON, run-manifest
JSON and an offline HTML summary. The distance to the decision threshold is
shown as a descriptive value. The 0.05 proximity flag is a heuristic and has
no validated clinical uncertainty interpretation.

### Workstation refinement · 2026-12-27

Use the Error explorer to inspect reused-development predictions or a saved local run. Select matrix cells to filter cases. Batch evaluation requires permission confirmation and a preflight review. Exports retain model, threshold and dataset identifiers. See [verification and limitations](QUASARIX_REFINEMENT_QA_20261227.md). The service binds to localhost and uses CPU ONNX inference.

### Final V1 workflows · 2026-12-29

Use Overview to open a confusion cell. In Error Explorer, select a reference
grade or source, inspect the local case and export the entire filtered set as
CSV. The percentage view uses the full cohort as its denominator. Dataset
Explorer summarizes only the pinned train/development manifest. Reserved
counts come from the pinned manifest record and no reserved images are opened.

Image Studio accepts one permission-cleared image. Batch Evaluation accepts
up to 300 JPEG/PNG files and 150 MiB per run. Review the preflight and confirm
inference. Reports contains the development snapshot and local run exports.
Threshold exploration changes the displayed descriptive counts only.

After a server restart, running jobs are marked interrupted. Open the run in
History and select **Resume remaining images**. Saved scores are retained;
remaining files are checksum-verified before inference. Failed files are
retried. Resume requires the same model and preprocessing. A stopped run with
no remaining inputs cannot be resumed. Run one local server per data directory.
Run copies and exports may contain sensitive information. Keep the data
directory outside shared or synced folders and delete copies when appropriate.

Recheck sprint evidence without overwriting the original report.

```powershell
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix_sprint --output "$env:TEMP\quasarix-sprint-recheck.json"
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix --output "$env:TEMP\quasarix-parity-recheck.json"
.\scripts\test_quasarix_desktops.ps1
```

The sprint verifier refuses to overwrite an existing output. Browser QA uses
isolated local run folders and previously used development images. To record
the captioned demo, run
`node .\scripts\record_quasarix_final_demo.mjs "$env:TEMP\quasarix-new-demo.webm"`
from the root. The recorder refuses to overwrite an existing file. Its default
destination is `docs/videos/quasarix-final-demo.webm`.

### Evidence Passport release · 2026-12-30

Open Overview for the frozen reused-development snapshot. Select **Inspect
misses** to view matching cases, or **Export report** for the HTML record.
Completed batch results use the same Passport. Candidate external inputs remain
unverified until provenance and overlap review are complete.

Check the local release fingerprint and demo pack without opening the locked
test.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/build
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix_demo_pack
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix_recovery
```

The recovery check starts and terminates only its own temporary loopback server
with synthetic images. For the private pack, confirm display rights before
showing or recording images. The bundled illustration gallery has attribution
and license metadata and does not have verified numeric grades. See the
[release report](QUASARIX_AUDITABLE_RELEASE_20261230.md).
