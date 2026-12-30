# Binary-v2 data audit

## Scope and accounting

The input is the previously reviewed D1 manifest. Its 69,907 rows are accounted for as 56,676 train, 6,616 development and 6,615 locked internal test. This is a migration of the reviewed subset. Earlier exclusions remain in the original audits and were not reintroduced. No raw image was moved, deleted or relabeled.

The [source accounting](../artifacts/audits/binary-release-20261225/source-accounting.json) records source-level binary counts for train/development, locked row counts and inherited mapping rules. The [manifest record](../artifacts/audits/binary-release-20261225/manifest_record.json) records hashes and grade counts. Original grades remain in the private local manifest. Grades 0–1 map to 0 and 2–4 to 1. Invalid and ungradable grades are rejected by the builder. The source manifest checksum is pinned.

## Source registry

| Source family | Reference | Use and limitations |
| --- | --- | --- |
| APTOS 2019 | [Competition data](https://www.kaggle.com/competitions/APTOS2019-blindness-detection/data) | Reviewed subset, original and inherited copies. Competition terms apply. |
| EyePACS | [Competition data](https://www.kaggle.com/c/diabetic-retinopathy-detection/data) | Original, cropped and inherited views. Crops are not independent cohorts. Review competition terms. |
| MMRDR CFP | [Dataset paper](https://www.nature.com/articles/s41597-026-07005-9) | CFP subset only. Reported reannotation of DDR images makes overlap a concern. Confirm dataset terms before redistribution. |
| DDR | [Official repository](https://github.com/nkicsl/DDR-dataset) | 3,383 screened official training images added to D1. Repository specifies CC BY-NC-SA 4.0 for the dataset. |
| DeepDRiD | [Official repository](https://github.com/deepdrdoc/DeepDRiD) | 366 screened regular training views added to D1. Confirm applicable terms before distribution. |
| Archive aliases | [Phase 2 lineage](../artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet) | `Moredataset3_Dataset2`, `archive_augmented_resized_V2`, `archive_dr_unified_v2` and `archive1_class_copy` have inherited APTOS/EyePACS mappings in the reviewed lineage. They are not independent sources. |

The D4 FDR26 intake, unverified candidates and remaining raw files are outside this binary manifest. Prior source reviews and exclusions remain in the [intake review](RETINA_NEW_DATA_INTAKE.md) and [Phase 2 gate](../artifacts/audits/retina-phase2-retry-phash-20261216/gate2_validation.json). Public image redistribution rights have not been established for every source.

## Checks and limits

The builder verifies original manifest, lineage and gate checksums, joins reviewed grades and split membership, and checks known group, patient and cached exact-hash separation. The preflight verified all train/development cached file hashes. The Phase 2 audit used heuristic duplicate matching. Some patient IDs are missing. The 3,749 later train-only additions lack Phase 2 group joins, so cross-source patient independence cannot be guaranteed. Labels are inherited source annotations and have not been clinically regraded in this migration. Test labels are not exported to the binary training manifest and no test predictions were generated.
