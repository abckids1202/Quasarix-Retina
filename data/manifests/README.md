# Local dataset manifests

All generated manifests are local research artifacts and are ignored by Git. Do not publish a manifest if it contains private paths or data identifiers.

## Canonical CSV columns

| Column | Meaning |
|---|---|
| `image_path` | Local path to one image. Stored as an absolute path by the import commands. |
| `grade` | Original integer grade from 0 through 4. |
| `source` | Dataset name, such as `aptos` or `idrid`. |
| `split` | `unassigned`, `train`, `val`, `test` (held-out internal evaluation), or `external` (separate dataset evaluation). |
| `subject_id` | Optional patient/subject grouping key; empty when the source does not provide one. |

## Dataset handling

- Keep downloaded archives and extracted images under `data/local/`; Git ignores this folder.
- APTOS uses `id_code` and `diagnosis` by default. Its import command never copies image files.
- IDRiD uses the grading CSV columns `Image name` and `Retinopathy grade` by default. It combines its training and testing grading partitions as `external` because the RetinaBench model is developed only on APTOS.
- The generic `split` command groups by `subject_id` when populated. If it is empty, it uses a stratified image-level split and records that limitation in the audit report. For APTOS, use the duplicate-aware split preparation so exact and near-duplicate images remain in one split; `subject_id` is still empty, so patient-independent separation cannot be guaranteed.
- The `test` split is an internal held-out split from labeled development data. Keep it untouched until final evaluation; it is not the same as a dataset source’s official unlabeled test folder and is not external validation.
- The binary target is derived at training time: grades 0–1 map to `grade_0_to_1`; grades 2–4 map to `grade_2_to_4`.
- Check source terms before displaying examples, distributing weights, or publishing derived artifacts. No dataset is copied into the repository by these commands.
