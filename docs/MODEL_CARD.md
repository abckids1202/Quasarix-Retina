# Model card · binary research candidates

## Model summary

- Model: D5/B0 aggregates five-grade D2 EfficientNet-B0 outputs. D6/B1 adapts its backbone with a new single-logit head. The earlier ResNet prototype is separate.
- Task: retinal fundus grade group 0–1 versus 2–4.
- D5 checkpoint SHA-256 `f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f`. D6 best checkpoint SHA-256 `996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`.
- D5 validation completed 2026-12-25. D6 run configuration is recorded in its output directory.
- Binary-v2 manifest and split counts are documented in the [readiness report](D6_TRAINING_READINESS.md).
- 384×384 RGB, ImageNet normalization. Training-only mild augmentation for D6.
- D6 uses seed 42, AdamW, head LR 1e-4 and final-block LR 1e-5, up to six epochs on the GTX 1650.
- D5 uses a fixed 0.5 threshold. D6 selected epoch 1 by development ROC-AUC and reports at 0.5. Scores are not calibrated probabilities.

## Intended and excluded use

Research demonstration only. Not a diagnostic, screening, triage, treatment, or clinical decision system. Scores are not calibrated probabilities unless separately assessed.

## Evaluation

[Evaluation report](EVALUATION_REPORT.md) shows D6 at 91.67% accuracy and 78.69% sensitivity on reused development data. Locked-test and external results are pending.

## Limitations and failure review

- D6 made 347 false negatives and 204 false positives at 0.5. Grade 2 recall was 71.44%. Detailed expert error review is pending.
- Results cover accepted gradable images only. Real-world input rejection and coverage have not been validated.
- Source/device differences and missing patient IDs limit generalization claims. No independent clinical evaluation has been established.

## Distribution

Keep the checkpoint, ONNX and debug APK private. Permission to train does not
establish redistribution rights for all source datasets.

## Mobile review · 2026-12-27

D6 remains the frozen mobile research demonstration baseline. Its ONNX SHA-256
is `123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`.
The [mobile verification report](MOBILE_VERIFICATION_REPORT.md) records actual
emulator checks and the outstanding physical-device gate. The app accepts only
bundled, prepared images and checks their outputs against PyTorch. It does not
accept real-person input. Open illustration captions lack verified numerical
grades and do not constitute an evaluation cohort.

The [DDR/MMRDR audit](evidence/mobile-20261227/ddr-mmrdr-development.json)
found 264 MMRDR development rows with pixel-similar DDR training candidates.
These heuristic matches can inflate development performance. The 91.67%
accuracy and other reported metrics are development estimates with this caveat.
No labels were changed and no locked-test data was opened. D12 failed its
[paired promotion comparison](evidence/mobile-20261227/d12-vs-D6.json)
and remains unpromoted. Independent, patient/source-separated validation and
qualified label review are required before clinical claims.

## Quasarix workstation · 2026-12-27

The workstation uses the frozen D6-B1 ONNX export, SHA-256
`123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`.
Its checkpoint SHA-256 is
`996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`.
It maps compatible grades 0–1 versus 2–4 using a fixed 0.5 threshold.
It does not predict an exact grade. Scores are uncalibrated.

The new [ONNX development evaluation](evidence/quasarix-development-20261227.json)
reproduced 91.67% accuracy and 78.69% sensitivity on 6,616 reused images.
Potential cross-source overlap limits interpretation. This is research
evidence only. No locked-test or independent clinical evaluation was performed.

## Final workstation verification · 2026-12-29

D6-B1 remains frozen. The workstation verifies the ONNX checksum and retains
the fixed 0.50 decision threshold. A threshold explorer is descriptive only;
it does not change the model or saved predictions. Four permission-cleared
illustrations passed preprocessing tensor checks and PyTorch/ONNX comparison
with maximum score difference 0.00002301. A 10-image reused-development
browser batch reproduced saved scores within 0.0001.

The model produces an uncalibrated binary score for grades 0–1 versus 2–4.
It does not output an exact grade or establish clinical gradability. Source
overlap and unknown patient links remain unresolved. See the
[final audit](QUASARIX_FINAL_SPRINT_AUDIT.md) and [QA report](QA_REPORT.md).
No training, label changes or locked-test evaluation occurred.

The 2026-12-30 interface release retains D6-B1 and threshold 0.50. The
checkpoint and ONNX hashes were checked. The Evidence Passport labels the
displayed cohort as reused development and highlights false negatives.
Independent performance remains unverified. See the
[release report](QUASARIX_AUDITABLE_RELEASE_20261230.md).
