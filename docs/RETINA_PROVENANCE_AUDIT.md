# Retinal label provenance audit

This audit resolves the previously selected manifest against recorded source annotations. It preserves the original image files and the earlier candidate audit. It produces a verified subset and a separate quarantine table. It does not create new splits or authorize training.

## Evidence and limitations

- The raw metadata inventory records source directory names, CSV columns and label frequencies, filename indicators and available documentation. Numeric folders alone do not establish a clinical grading scale.
- The [official MMRDR README](https://figshare.com/articles/dataset/MMRDR/29423747) specifies the CFP 0–4 scale. The local CFP annotation schema and grade distribution match the published dataset. The official archive's individual annotation rows were not independently downloaded and compared.
- Direct APTOS and EyePACS labels are joined by source image ID. EyePACS crops are checked against both local annotation tables. Inherited labels require an exact hash match or both a source-ID link and a high-correlation image comparison to an annotated source. Image-only matches remain quarantined.
- The image comparisons are heuristic. Their central-circle correlation can miss crops, arbitrary rotations and other transformations. A passing match does not constitute independent clinical regrading.
- `origin_group` uses an annotated source ID when resolved. Quarantined groups are prior candidate clusters that can include filename or perceptual links. They do not establish patient identity.
- The audit covers the earlier selected 265,342 rows. Exclusions remain recorded in `full_candidate_audit.csv`.

## Reproduce in PowerShell

Use a new output directory for each audit. The scripts refuse to overwrite existing results. The commands below assume the project GPU environment already has Pillow and NumPy.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Root = 'C:\Users\charl\Downloads\Diabetes'
$Prepared = Join-Path $Root 'prepared_full_training_v2'
$Audit = Join-Path (Resolve-Path '.').Path ('artifacts\audits\provenance-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Audit | Out-Null
& $Py -m pip install --target '.audit_vendor' --no-deps 'pyarrow==26.0.1'
Invoke-WebRequest 'https://ndownloader.figshare.com/files/55763186' -UseBasicParsing -OutFile (Join-Path $Audit 'MMRDR_official_README.md')
& $Py -u .\scripts\inventory_retina_provenance.py --root $Root --output (Join-Path $Audit 'raw_metadata_inventory.json')
& $Py -u .\scripts\check_retina_transforms.py --audit (Join-Path $Prepared 'full_candidate_audit.csv') --links (Join-Path $Prepared 'near_duplicate_links.csv') --output (Join-Path $Audit 'transform_check')
& $Py -u .\scripts\verify_retina_lineage.py --root $Root --prepared $Prepared --evidence $Audit --output (Join-Path $Audit 'lineage_check')
& $Py -u .\scripts\resolve_retina_provenance.py --root $Root --prepared $Prepared --evidence $Audit --lineage (Join-Path $Audit 'lineage_check') --output (Join-Path $Audit 'resolved')
& $Py -u .\scripts\validate_retina_provenance.py --directory (Join-Path $Audit 'resolved') --lineage (Join-Path $Audit 'lineage_check')
& $Py -u .\scripts\summarize_retina_resolution.py --directory (Join-Path $Audit 'resolved')
```

Check `$LASTEXITCODE` after each Python command and stop if it is nonzero. The final `gate1_validation.json` reports table-integrity checks for the verified subset. `verified_vs_quarantined_by_source_grade.csv` contains the source and grade breakdown. Quarantine grades are the earlier observed values and must not be used as training targets.

Phase 2 remains necessary to assess cross-split duplicate and patient overlap. No patient IDs are available for every source.

## December 16 audit results

The final tables are in `artifacts/audits/retina-provenance-20261216/resolved_verified`. Earlier `resolved_v1`, `resolved_v2` and `resolved_final` directories are preliminary passes. Use the `resolved_verified` tables for the gate review.

- 66,162 rows have documented mappings under the audit rules. 199,180 rows remain quarantined.
- Of the original 170,028 provisional rows, 10,992 were resolved through the MMRDR CFP mapping. The remaining 159,036 stayed quarantined.
- An additional 40,144 previously nonprovisional rows lacked sufficient corroboration and were quarantined.
- The Gate 1 table-integrity check passed for the verified subset. Phase 2 was not run.

The raw metadata inventory and transform checks are stored alongside the final tables. The official MMRDR README checksum matched the Figshare metadata. The local CFP label distribution matched the published distribution, but the official per-image annotation file was not independently compared. Treat the source mapping as documented and the local image-to-label association as subject to that limitation.
