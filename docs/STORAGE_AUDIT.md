# Storage audit · 2026-12-24

No files were deleted or moved. Sizes are logical GiB, with approximately 4.21 GiB free on C: at the end of inspection. Reclaimed space can differ due to hardlinks and filesystem allocation.

## Highest-confidence redundant copies

| Location under Downloads/Diabetes | Size | Evidence |
|---|---:|---|
| `Moredataset2` | 8.012 GiB | All 3,662 renamed images matched the corresponding original files in `aptos2019-blindness-detection/train_images` by SHA-256. They are separate file identities. The old audit marked 3,600 inherited labels verified and 62 as original duplicate-label conflicts. |
| `DDR-train-sample-1GiB` | 1.000 GiB | All 1,084 sample images matched files in `DDR-extracted-full` by SHA-256. They are separate file identities. Preserve the small sample report and labels if needed. |

These copies are not needed for the current D1/D3 cache-based runs. Older manifests may reference the old paths. Preserve the original sources, prior audits and any required historical replay files before removing copies.

## Larger optional archives and exports

| Location | Size | Considerations |
|---|---:|---|
| `Downloads/Diabetes/DDR-dataset.zip` | 14.103 GiB | Ten original archive parts. The earlier full extraction was CRC-verified and remains in `DDR-extracted-full`. Prefer moving all ten parts together to external storage before removing the local archive. Retain the extracted data for rebuilding. |
| `%LOCALAPPDATA%/RetinaBench/kaggle-phase6-private-20261217/phase6_images_*.zip` | 3.94 GiB | All 66,158 ZIP images and corresponding D1 cache images matched their SHA-256 manifest hashes. These ZIPs are an additional Kaggle upload package. Preserve the manifest, provenance, scripts and resume checkpoints in the parent folder. Keep or back up ZIPs if needed for re-upload. |
| `Downloads/Diabetes/aptos2019-blindness-detection/test_images` | 1.503 GiB | Unlabeled competition images, unused by the current training. Keep if needed for competition or future analysis. |

## Preserve for current work

- `aptos2019-blindness-detection/train_images` and `train.csv` are the original APTOS source.
- `archive (3)` contains EyePACS originals, cropped variants and labels used in the development data. Crops are not independent images, but are referenced by the existing mix.
- `DDR-extracted-full`, `DeepDRiD-1.1` and `Moredataset4` contain source data used in the screened mix. MMRDR reannotations in `Moredataset4` are not independent of DDR, but their labels are distinct.
- `Moredataset3` has unresolved mixed provenance and some screened rows in the mix. Preserve until the source and replay requirements are resolved.
- `%LOCALAPPDATA%/RetinaBench/d1-data` and checkpoints, manifests, audit reports and run histories should be retained.
- The D1, DeepDRiD-mix and SSL caches share hardlinked image files. In a 250-file sample, D1 and each of the other two caches referred to the same physical files. Removing a linked folder alone may reclaim almost no image space. Phase 3 also showed multiple file links in the sample. Do not count each logical cache size as recoverable space.

`archive` and `archive1` contain identical Messidor label CSVs. Retain one copy of the labels and readme. Other files in `archive` and `archive (1)` include unrelated text datasets. Their use outside this project was not checked.
