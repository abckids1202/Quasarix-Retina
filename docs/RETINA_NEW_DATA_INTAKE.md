# New retinal data intake

## 2026-12-24 local audit

Evidence is in [summary-v2.json](../artifacts/audits/new-retina-intake-20261224/summary-v2.json). The original summary is retained. The audit reads local files and does not modify images, train a model, or score the held-out test set.

| Source | Local findings | Decision |
| --- | --- | --- |
| FDR26 | 3,000 images, 2,999 exact metadata joins. Among joined files, 2,839 distinct SHA-256 hashes, 62 conflicting-label hash groups. Removing all conflicting hashes and retaining one per remaining hash leaves 2,777 candidates. Grades 0–4: 485 / 630 / 515 / 592 / 555. | Highest-priority candidate. Verify original image archive, resolve the unmatched ID and conflicting labels, establish patient grouping and grading crosswalk before intake. |
| BMRD | 931 DR-folder files, of which 896 have local Level 1–4 folder labels. These have 779 distinct hashes and 45 conflicting-level groups. Other disease folders are not DR-negative labels. | Hold. The published four-level scale needs a documented crosswalk to five grades. |
| SRahim | 593 files provisionally mapped from the README; seven unmapped files excluded. Two conflicting-label hash groups leave 589 distinct unambiguous candidates. | Optional research-only candidate pending rights, provenance and overlap review. |
| Multi-Class Retinal Fundus | Local ZIP has 5,500 images; release describes 5,500 augmented images and 1,222 originals, including 335 DR originals. | Hold augmented copies. Obtain originals and parent IDs before considering intake. |
| MAPLES-DR / Retinal-Lesions | Local MAPLES files include annotations derived from Messidor; Retinal-Lesions folder contains documentation, and the project describes EyePACS-derived images. | Do not count these as independent new fundus photos. |

FDR26 metadata matches the published v3 MD5. This does not authenticate the extracted images. The local conflicting hashes are an observation about these local files. FDR26 uses ALFEDIAM grades, so matching grade names alone does not prove equivalence to our target scale. The separate vessel masks are not extra fundus photos.

Sources: [FDR26](https://zenodo.org/records/23101200), [BMRD](https://data.mendeley.com/datasets/959whsbc6v/1), [SRahim](https://github.com/SRahimDR/DR-image-dataset), [Multi-Class Retinal Fundus](https://data.mendeley.com/datasets/z227d626vm/1), [Retinal-Lesions](https://github.com/WeiQijie/retinal-lesions).

### Verification limits

The audit compares exact file hashes to the legacy audit and between the three individually scanned sources. The legacy audit predates DDR and DeepDRiD additions. This is not a complete overlap check. Re-encoding, crops, rotations, patient overlap and label disagreements can remain. No verified patient grouping or clinical grade crosswalk has been established. Do not treat the candidate counts as a guaranteed number of independent patients or as a training manifest.

### Reproduce

From the project root in PowerShell, choose a new output filename each time.

```powershell
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
& $Py -u .\scripts\audit_new_retina_sources.py `
  --root "$env:USERPROFILE\Downloads\Diabetes" `
  --legacy-audit "$env:USERPROFILE\Downloads\Diabetes\prepared_full_training_v2\full_candidate_audit.csv" `
  --output .\artifacts\audits\new-retina-intake-recheck.json
```

The script refuses to overwrite an existing report. It does not change training manifests.

### Next experiment

Confirm source rights and FDR image integrity against the official release, review the 62 conflicting hashes, resolve grade definitions and obtain patient identifiers where possible. Check duplicates and near-duplicates against the complete current D1 sources, including DDR and DeepDRiD. Exclude unresolved cases from training while retaining an audit trail. Keep known patient and verified duplicate groups in one split.

Freeze the existing held-out test set. Compare a D3 baseline against a matched one- or two-epoch trial with the verified FDR training portion, using the same validation protocol and reporting accuracy, QWK, macro F1 and each grade's recall. If FDR is used for training, it cannot also serve as independent external validation. A separate patient-independent external cohort remains necessary. The 90% target is unverified.
