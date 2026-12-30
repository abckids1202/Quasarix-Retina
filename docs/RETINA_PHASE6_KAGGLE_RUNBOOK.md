# Phase 6 · Kaggle migration and training

## Status and scope

The private upload package is prepared locally at
`%LOCALAPPDATA%\RetinaBench\kaggle-phase6-private-20261217`.
It contains 32 image archives, a relative-path CSV manifest, a checksum index,
the runner and model module, and a resumable Phase 5 checkpoint pair.
It also includes `phase6_provenance.json` with path-free Phase 3–5 audit
summaries, source counts and references.
The package is approximately 4.12 GiB including checkpoints and archives.
The local originals and previous audit outputs remain in place.

The source manifest excluded the four flagged nearly black images. The portable
manifest contains 52,927 training, 6,616 validation and 6,615 test images.
Every packaged image and archive was independently SHA-256 checked. The
validation report is in
`artifacts/audits/retina-phase6-20261217/bundle_validation.json`.
The upload contains research images and derived checkpoints. Confirm your
source permissions, privacy requirements and Kaggle terms permit private cloud
storage before uploading. Keep the dataset and notebook private. The manifest
uses pseudonymous filenames and omits local paths and patient identifiers.
Pseudonymization does not guarantee image anonymity.

The exported local checkpoint contains 17 completed epochs and 16,000 training
examples of epoch 18. Its best validation QWK was approximately 0.8020 at epoch
17. The local process was stopped after its last durable checkpoint for the
migration. No held-out test evaluation had started. The exported snapshot is
the recovery point, so work after its last checkpoint is repeated.

## 1. Configure your Kaggle account in PowerShell

Run from the project folder. Replace the username with your actual Kaggle
username. Use Python 3.11 or later for the current Kaggle CLI.

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Upload = Join-Path $env:LOCALAPPDATA "RetinaBench\kaggle-phase6-private-20261217"
$Owner = "YOUR_KAGGLE_USERNAME"
& $Py .\scripts\configure_retina_kaggle.py --owner $Owner --bundle $Upload
if ($LASTEXITCODE -ne 0) { throw "Configuration failed" }
& $Py -m pip install --upgrade kaggle six
if ($LASTEXITCODE -ne 0) { throw "Kaggle CLI installation failed" }
$Kaggle = Join-Path (Split-Path $Py) "kaggle.exe"
& $Kaggle auth login
if ($LASTEXITCODE -ne 0) { throw "Kaggle login failed" }
```

If OAuth is unavailable, use the official token instructions at
https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication .
Keep credentials outside the project and upload directory. Never paste tokens
into chat or a notebook.

## 2. Create the private dataset

This uploads the package to your Kaggle account. The command omits the public
flag. Check the visibility in Kaggle after creation.

```powershell
& $Kaggle datasets create -p $Upload -t
if ($LASTEXITCODE -ne 0) { throw "Dataset creation failed" }
& $Kaggle datasets status "$Owner/retina-phase6-private"
```

Wait until processing completes. The upload may take time. If a dataset with
that slug already exists, inspect it first. To deliberately create a new
version of your own existing private dataset, use
`& $Kaggle datasets version -p $Upload -t -m "Phase 6 bundle update"`.
The `-t` option preserves the CSV rather than converting it.

## 3. Push and run the private notebook

The generated `kaggle/kernel-metadata.json` requests GPU T4 ×2 and disables
internet access because the checkpoint includes the model weights. Kaggle
controls hardware availability and your current quota. A push starts a
committed run. The timeout below leaves room within a 12-hour session.

```powershell
& $Kaggle kernels push -p .\kaggle --accelerator NvidiaTeslaT4 -t 39600
if ($LASTEXITCODE -ne 0) { throw "Notebook push failed" }
& $Kaggle kernels status "$Owner/retina-phase-6"
```

Alternatively create a private dataset in the Kaggle UI from the upload
directory, import `kaggle/retina_phase6.ipynb`, attach the dataset, select
GPU T4 ×2, and choose Save & Run All. Internet can remain off with the bundled
checkpoint. A committed run can continue after closing the browser, subject to
Kaggle session and quota limits.

## 4. What the notebook does

1. Locate the input bundle and verify the code and manifest checksums.
2. Extract and verify images into `/tmp/retina_phase6_data`. If Kaggle has
   unpacked the archives, the runner verifies those files instead. Extraction
   checks integrity across all splits and does not score test images.
3. Benchmark 2 and 4 loader workers on training images and synthetic GPU batches
   of 32, 64 and 128. The report records throughput and memory. The resumed
   optimizer schedule keeps batch 32. The fastest measured loader setting is
   used for the remaining steps.
4. Run a separate one-pass 512-image training sanity check with 128 validation
   images. Verify both GPUs participated, FP32 validation is finite, and the
   checkpoint reloads. This check does not update the resumed model.
5. Resume the Phase 5 checkpoint using FP16 training with gradient scaling,
   FP32 validation, AdamW, the original cosine schedule, and the original
   ordinal objective. Select the best validation QWK checkpoint. Stop at 20
   total epochs or after five epochs without improvement in the combined
   validation monitor (0.7 QWK + 0.3 macro F1).
6. Only after training finishes, evaluate the selected checkpoint once on the
   6,615 held-out test images. Save accuracy, QWK, macro F1, per-grade metrics
   and the confusion matrix in `final_test_report.json`.

The runner saves `latest.pt` every 500 batches and each epoch, and
`best_qwk.pt` when validation QWK improves. Reports and checkpoints live in
`/kaggle/working/retina_phase6`. The time guard pauses after approximately
eight training hours and returns normally so the committed version can save
its outputs. Short benchmarks vary. Actual epoch time and accuracy require a
Kaggle run and cannot be guaranteed.

Before each stage, a synthetic FP16 kernel probe checks the GPU backend.
If cuDNN produces non-finite values, the runner retries with cuDNN disabled
and records the setting in `backend_report.json`. Training may be slower in
that case. If the second probe fails, the stage stops. A synthetic CUDA smoke
test passed locally on one GTX 1650 with this fallback. Kaggle's two T4s still
need their own verification.

## 5. Resume after a session pause

Wait for the previous committed version to finish and confirm its output
contains `retina_phase6/latest.pt` and `retina_phase6/best_qwk.pt`. A forced
termination can lose the working directory. The time guard reduces that risk.
Create a distinct private notebook referencing the prior notebook output.
For example, after the initial run pauses:

```powershell
& $Py .\scripts\configure_retina_kaggle.py --owner $Owner --bundle $Upload `
  --kernel-slug "retina-phase-6-resume-2" --previous-kernel "$Owner/retina-phase-6"
if ($LASTEXITCODE -ne 0) { throw "Resume configuration failed" }
& $Kaggle kernels push -p .\kaggle --accelerator NvidiaTeslaT4 -t 39600
if ($LASTEXITCODE -ne 0) { throw "Resume push failed" }
& $Kaggle kernels status "$Owner/retina-phase-6-resume-2"
```

In the UI, duplicate the notebook, attach the prior notebook's output as an
input, and run the new private version. Attach only one previous Phase 6
output. The runner prioritizes an existing working checkpoint, then an attached
output, then the bundled local snapshot. It verifies the manifest and checkpoint
settings before resuming. A completed or already-started test evaluation
blocks automatic repeat evaluation. If a test evaluation was interrupted,
preserve the marker and review the interruption before any manual action.
The guard applies to the working directory and attached outputs. A completely
new session cannot see an unattached prior run, so do not push the initial
notebook again after a final test has started or completed.

## 6. Retrieve results

```powershell
& $Kaggle kernels status "$Owner/retina-phase-6"
& $Kaggle kernels output "$Owner/retina-phase-6" -p ".\artifacts\runs\kaggle-phase6"
```

For a resumed run, substitute its notebook slug. Download from the completed
version that contains the final report. Keep the report, history, checkpoints,
benchmark and dry-run reports together. Do not use test results to tune the
model. Unknown patient IDs and possible undiscovered duplicate relationships
limit independence. These results are research-only and need independent
external validation before clinical use.

## Local verification and recovery

Run the synthetic portability tests with
`& $Py -m unittest discover -s tests -p test_retina_phase6_portable.py -v`.
To recheck the full local package:

```powershell
& $Py -u .\scripts\verify_retina_phase6_bundle.py --bundle $Upload `
  --report ".\artifacts\audits\retina-phase6-20261217\bundle_validation.json"
```

The checksum report records package integrity. It does not certify clinical
labels or verify Kaggle GPU execution. The prior provenance and split audits
remain in `artifacts/audits` and their runbooks in `docs`. The package exporter
is `scripts/export_retina_phase6.py`. It refuses to overwrite an existing
output directory.
After a new export, add the audit summaries with
`scripts/export_retina_phase6_provenance.py --bundle <bundle> --phase3 <audit-directory> --phase5 <audit-directory>`.

## References

- [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)
- [Kaggle CLI authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)
- [Dataset commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
- [Notebook commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- [Notebook metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)
