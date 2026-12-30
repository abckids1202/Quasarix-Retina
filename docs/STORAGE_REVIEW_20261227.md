# Storage review · 2026-12-27

Read-only inventory of Downloads/Diabetes. No dataset was deleted or moved.
The [pinned review](evidence/storage-review-20261227-v2.json) counts logical
bytes and compares existing raw paths in the native index against the exact
binary-v2 train/development manifest. It does not read locked-test rows or
prove the absence of historical references. Logical size may differ from
reclaimable space due to hardlinks, compression or cloud storage.

## Keep

| Folder | Logical size | Evidence |
| --- | ---: | --- |
| `aptos2019-blindness-detection` | 9.53 GiB | 3,082 indexed train/development paths present |
| `archive (3)` | 7.41 GiB | 40,536 EyePACS and cropped source paths present |
| `Moredataset4` | 7.93 GiB | 9,911 MMRDR paths present; reannotations can differ from DDR |
| `Moredataset3` | 4.93 GiB | 2,044 indexed source paths present |
| `DDR-extracted-full` | 14.10 GiB | D1 added 3,383 DDR training images; original source lineage is not in the native index |
| `DeepDRiD-1.1` | 1.32 GiB | D1 added 366 regular training views; original source lineage is not in the native index |
| `archive (1)` | 0.21 GiB | 449 indexed archive-copy paths present |

The current binary cache can run without all raw originals, but those originals
are important for provenance, auditing and rebuilding. The index also records
3,521 paths under `archive` that no longer exist. Preserve its labels and
locate the original files before changing anything there. The lack of a raw
index entry for DDR and DeepDRiD does not mean they are unused.

## Candidates to archive elsewhere

- The 3.41 GiB `A Multi-Class Retinal Fundus Image Dataset for Dee` folder
  contains one ZIP and has no indexed active references. Prior intake flagged
  this source as apparently augmented. Preserve the archive elsewhere if useful.
- `Fundus_FDR26` and `vessels_FDR26` have no active binary-v2 references.
  FDR26 was used in a historical D4 experiment. The
  [archive comparison](evidence/fdr26-archive-copy-20261227.json) matched all
  3,000 extracted JPGs byte-for-byte to the local Zenodo ZIP, with no extras.
  The 1.61 GiB extracted FDR26 folder is a strong candidate to archive or
  remove after backing up the ZIP, spreadsheet and audits to a separate drive.
  Re-extract to the expected path for historical replay. Vessel masks are
  separate data and were not included in that comparison.
- `Bangladesh Multi-Disease Retinal Dataset (BMRD)` and
  `DR-image-dataset-main` had no active references and were excluded after
  label/provenance review. Archive if you want to revisit those studies.
- `24328660` and `archive (2)` have no active indexed references. Their
  contents include derived/other material. Review ownership and provenance
  before removing them. No duplicate-byte verification was done for them.

Keep `%LOCALAPPDATA%\RetinaBench\d1-data`, all current manifests, model
checkpoints, run histories, audit reports and source labels. Older preparation
folders mostly contain small manifests. Preserve them for replay. Do not
delete caches based on folder size alone because some files are hardlinked.

## Before removing a local copy

Copy the candidate to a separate drive, verify its checksum or a file-by-file
comparison, confirm no historical run needs the original path, and only then
decide whether to remove the local copy. Keep a backup of labels and audits.
No automatic deletion is implemented.
