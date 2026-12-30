# Data card · binary-v2 research manifest

## Project and task

- Task: binary DR severity classification, grades 0–1 versus 2–4.
- Intended use: research and portfolio demonstration only.
- Excluded use: diagnosis, screening, triage, treatment recommendations, or patient-care decisions.

## Dataset inventory

| Dataset | Source URL | Role | License/terms reviewed | Images used | Patient IDs available |
|---|---|---|---|---:|---|
| APTOS 2019 | https://www.kaggle.com/c/aptos2019-blindness-detection/data | Development, validation, and internal held-out test | Review competition terms | 3,662 labeled images | No patient IDs in supplied files |
| IDRiD | https://idrid.grand-challenge.org/Data/ | Not established as an untouched external cohort | Verify terms and prior exposure before use | No new external test | Not verified |

The reviewed D1 manifest also includes EyePACS, cropped EyePACS, MMRDR CFP, DDR and DeepDRiD train-only additions, and inherited APTOS/EyePACS records in archive folders. Inherited copies are not independent cohorts. Source mappings and earlier audit limitations are recorded in the Phase 2 lineage manifest and the binary manifest's `mapping_rule` column. Review each original source's terms before redistribution.

## Audit record

- Manifest: `%LOCALAPPDATA%/RetinaBench/binary-v2-manifests/train_val.csv`, SHA-256 `e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`.
- Audit: [manifest record](../artifacts/audits/binary-release-20261225/manifest_record.json), [Phase 2 gate](../artifacts/audits/retina-phase2-retry-phash-20261216/gate2_validation.json) and [readiness report](D6_TRAINING_READINESS.md).
- Train 41,847 lower severity / 14,829 moderate-or-worse; development 4,988 / 1,628; 6,615 internal test rows locked.
- Known patient and duplicate groups do not cross splits. Patient IDs are missing for some images, and 3,749 train-only additions lack Phase 2 group joins. Independence cannot be guaranteed.
- All train/development cached image hashes passed the binary preflight. Prior heuristic duplicate checks and inherited labels cannot establish clinical grade correctness.

## Public assets

List every image displayed in the portfolio, its source, license, attribution, and any permission conditions. Do not add APTOS competition images to the public gallery.
