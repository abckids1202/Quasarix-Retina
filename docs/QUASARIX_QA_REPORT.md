# Quasarix verification · 2026-12-27

## Decision

GO for a private, local research demonstration on this Windows workstation. NO-GO for clinical screening, public deployment, or claims of independent validation.

## Model and data

The D6 checkpoint SHA-256 was verified as `996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`. The ONNX SHA-256 is `123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`. The model accepts 384×384 RGB with Pillow bilinear resizing and scaling to −1 through 1. The threshold is 0.5. Scores are uncalibrated.

Four permission-cleared illustrations matched their saved Python tensor hashes and saved PyTorch scores within 0.0001. These are illustration parity checks, not expert-labeled evaluation cases. [Parity and local timing](evidence/quasarix-parity-20261227.json) records the measured cold load, median and p95. Timing varies with machine load.

## Reused development benchmark

The pinned train/development manifest SHA-256 is `e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`. Only its 6,616 development images were opened for the benchmark. Each image checksum was verified. ONNX CPU inference took 335.81 seconds including reads and scoring, with concurrent workstation QA. This is a measured run, not a controlled throughput benchmark.

| Metric | Result |
| --- | --- |
| Accuracy | 91.67% |
| Sensitivity | 78.69% |
| Specificity | 95.91% |
| Balanced accuracy | 87.30% |
| ROC-AUC | 0.9563 |
| True negative / false positive | 4,784 / 204 |
| False negative / true positive | 347 / 1,281 |

The 500-draw known-group bootstrap gave 95% intervals of 90.71–92.54% for accuracy, 75.77–81.38% for sensitivity and 95.17–96.55% for specificity. Group identifiers do not guarantee patient independence. Grade 2 accounted for 315 misses and grade 1 for 126 false positives. The results agree with the historical D6 confusion counts. [Aggregate evidence](evidence/quasarix-development-20261227.json) includes per-source and per-grade counts and curves. The private per-case predictions are in `%LOCALAPPDATA%\QuasarixRetina\evidence\d6-development-20261227\predictions.csv`.

## Limitations and blockers

The earlier DDR/MMRDR overlap audit flagged 264 development rows as heuristic matches to training candidates, including 25 binary disagreements. The current development manifest also includes inherited archive-source mappings. These require independent provenance review. No labels were changed. This development score may be optimistic.

The workstation checks exact image hashes against the pinned train/development manifest when available. It does not establish near-duplicate, patient, site, grading or licensing independence for new uploads. Clinical gradability and modality are not automatically verified. The four illustrations have no verified numerical reference grades. A larger permission-cleared graded demo set and independently audited external cohort remain pending.

The locked test was not opened or evaluated. No training was started. Android artifacts and prior checkpoints were preserved. Browser testing was local and used bundled illustrations and synthetic labeled fixtures. A separate network-disabled test and external clinical validation remain pending.

## Screenshots

[Overview](screenshots/quasarix-local/overview.png) · [Synthetic batch results](screenshots/quasarix-local/synthetic-results.png) · [Development evidence](screenshots/quasarix-local/development-evidence.png)

## Reproduce

See [the local runbook](QUASARIX_RUNBOOK.md). Run `scripts/test_quasarix.ps1` for unit, parity, production build and browser checks. The development command is documented in the runbook and writes to a new private output directory.


## Final QA

The final production build passed. Five Python tests and four Playwright
tests passed. Browser checks covered real ONNX inference on an open illustration,
model-input preview and zoom, reference reveal, synthetic labeled batch
evaluation, confusion-cell navigation, exports, confirmed deletion and the
development evidence page. The browser test blocked non-local requests and
observed none. An operating-system network-disconnected test remains pending.

The local batch CLI was tested with a synthetic image and a forbidden split
marker. It rejected the forbidden marker before opening the referenced image.
A browser test initially counted a local blob preview as an external request.
The check was corrected and the full suite passed.
