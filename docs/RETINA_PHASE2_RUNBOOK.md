# Retinal Phase 2 group splitting

Phase 2 reads the verified provenance subset, rechecks file SHA-256 values, computes perceptual hashes, and creates an internal group-aware split. It does not preprocess images or train a model.

## Method

- Each EXIF-oriented image is hashed in four rotations and their horizontal reflections. The 64-bit pHash uses the low-frequency DCT coefficients with the DC bit excluded. The 64-bit dHash uses horizontal differences on a 9×8 grayscale image.
- Within each hash type, every orientation is compared using Hamming distance at most 5. The exact multi-index search uses three bit blocks. A match within distance 5 must have at least one block within distance 1, and candidates are checked against the full hash.
- Union-find combines hash matches, known patient IDs and annotated origin groups. EyePACS patient and laterality IDs use the documented `number_left`/`number_right` convention. MMRDR `lr` gives laterality only. Missing patient IDs remain missing.
- A seeded, group-level assignment minimizes deviations from the 80/10/10 grade and row targets. Rows are retained; collapsing means grouping, not deleting images. Hash matches can include unrelated images and may miss transformed copies.
- The disk validator reopens the saved artifacts, checks row and label conservation, and rechecks hash links and known patient/group separation. It also rejects the split if the largest group exceeds the largest target split.

## Run

Use a new output directory. The project environment needs NumPy, SciPy and Pillow. The isolated `.audit_vendor` directory needs PyArrow as described in the [provenance audit](RETINA_PROVENANCE_AUDIT.md), plus Numba and llvmlite for the exact hash search. Install the versions used for this run into that directory with the project Python.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
& $Py -m pip install --target .audit_vendor --no-deps numba==0.68.1 llvmlite==0.50.0
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
```

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Manifest = '.\artifacts\audits\retina-provenance-20261216\resolved_verified\master_manifest.parquet'
$Output = '.\artifacts\audits\retina-phase2-20261216'
& $Py -u .\scripts\prepare_retina_phase2.py --manifest $Manifest `
  --mmr-annotations 'C:\Users\charl\Downloads\Diabetes\Moredataset4\ResearchFILES\RetinK DR Dataset\MMRDR-CFP\RetinKANNOT.csv' `
  --output $Output --workers 4 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Phase 2 failed. Inspect gate2_validation.json.' }
& $Py -u .\scripts\validate_retina_phase2.py --directory $Output --manifest $Manifest
if ($LASTEXITCODE -ne 0) { throw 'Phase 2 disk verification failed.' }
```

The output includes `image_hashes.parquet`, `phase2_split_manifest.parquet` and `gate2_validation.json`. The manifest retains the earlier split as `prior_split`. Use the new split only when both the gate and disk verification pass. The disk validator returns exit code 2 when the target is ruled out by the largest group.

## Result for the December 16 run

The [gate report](../artifacts/audits/retina-phase2-20261216-validated/gate2_validation.json) records a failed gate. The zero-overlap and row-conservation checks passed, but the largest connected group contains 66,102 of 66,162 images. The proposed split has 66,102 train, 30 validation and 30 test images. This is unsuitable for the requested evaluation. The saved split is diagnostic only. Do not use it for Phase 3.

The [hash diagnostics](../artifacts/audits/retina-phase2-20261216-validated/gate2_group_diagnostics.json) show that dHash alone links 65,940 images into one component, while pHash alone links 39,878. These are hash-connected groups, not verified duplicate sets. A future change to the matching rule needs review and a new split.

To reproduce the independent hash-type diagnostics on a saved run.

```powershell
& $Py -u .\scripts\diagnose_retina_phase2.py --directory '.\artifacts\audits\retina-phase2-20261216-validated'
```

Unknown patient IDs limit patient independence. The split contains previously used data and cannot serve as a new external evaluation. Inspect large groups and hash-cluster grade disagreements before proceeding.
