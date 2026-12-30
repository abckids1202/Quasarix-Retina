# Retinal Phase 2 retry

The first Phase 2 attempt failed because loose, transitive hash links formed a 66,102-image group. This retry leaves that run and the original images intact. It produces a new internal split for review and stops before Phase 3.

## Method

1. Read the previous split and its SHA-256-checked hash cache. Keep all verified rows and labels.
2. Search pHash independently at Hamming distance at most 2. Original views are included. Rotated or reflected views must pass dimension checks before pixel comparison. Aspect ratios may differ by at most 2%; transformed views must also have dimensions within 10%.
3. Verify non-exact candidates on cropped, 128×128 grayscale fundus thumbnails. Require local SSIM at least 0.97 and normalized RMSE at most 0.06 within the central ellipse. Exact SHA-256 matches are grouped separately. Raw bytes are rechecked for files used as evidence.
4. Group verified pairs, known patient IDs and annotated origin groups. Assign entire groups to a seeded, grade-stratified 80/10/10 split.
5. Reopen the output and verify row conservation, the pair evidence, reconstructed groups, split separation and class counts. The gate requires the largest group to be at most 1% of rows and split and per-grade allocations to be within two percentage points of their targets.

Hash and pixel checks are heuristics. They can miss transformed copies and can occasionally match unrelated eyes. Known patient IDs are kept together. Missing IDs prevent a guarantee of patient independence. The split is internal and includes previously used data, so it cannot replace external validation.

## December 16 result

The [Gate 2 report](../artifacts/audits/retina-phase2-retry-phash-20261216/gate2_validation.json) passed. All 66,162 rows were retained. The strict pHash search produced 31,987 candidate pairs, of which 4,510 passed pixel verification. The largest connected group contained 10 images. The validator found zero cross-split overlaps for known patients, origin groups, verified duplicate groups and split groups.

| Grade | Train | Validation | Test |
|---|---:|---:|---:|
| 0 | 35,385 | 4,423 | 4,423 |
| 1 | 4,522 | 565 | 565 |
| 2 | 8,820 | 1,103 | 1,103 |
| 3 | 1,983 | 248 | 248 |
| 4 | 2,220 | 277 | 277 |
| Total | 52,930 | 6,616 | 6,616 |

Patient IDs remain unknown for 18,645 rows. The gate establishes separation for known identifiers and detected duplicate groups only.

## Reproduce in PowerShell

Use the same project Python and `.audit_vendor` dependencies described in the [Phase 2 runbook](RETINA_PHASE2_RUNBOOK.md). Choose a new output directory for every attempt.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Previous = '.\artifacts\audits\retina-phase2-20261216-validated'
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$Output = ".\artifacts\audits\retina-phase2-retry-phash-$Stamp"
& $Py -u .\scripts\retry_retina_phase2.py --previous $Previous --output $Output --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Retry failed. Inspect the output directory.' }
& $Py -u .\scripts\validate_retina_phase2_retry.py --previous $Previous --directory $Output
if ($LASTEXITCODE -ne 0) { throw 'Gate 2 failed. Inspect gate2_validation.json.' }
Get-Content (Join-Path $Output 'gate2_validation.json') -Raw
```

The output includes `phase2_split_manifest.parquet`, `verified_duplicate_pairs.parquet` and `gate2_validation.json`. Only a report with `status` set to `passed` and `usable_for_phase3` set to `true` passes the gate. The pair file records the accepted evidence. The previous split and hash-cluster ID are retained in the new manifest for traceability.

To run unit tests without starting the image scan.

```powershell
& $Py -m unittest discover -s tests -p 'test_retina_phase2*.py' -v
```
