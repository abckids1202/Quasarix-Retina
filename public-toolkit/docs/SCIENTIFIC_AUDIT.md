# Scientific audit · 2026-12-31

## Evidence checked

`audit.py` verifies the pinned train/development CSV SHA-256
`e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`.
It checks saved report hashes and reconciles each development source/grade
denominator against the manifest. The final output is
[audit-aggregate-v3.json](audit-aggregate-v3.json). Earlier v1 and v2 files
are superseded audit drafts. The first draft looked for patient fields absent
from this schema, and the second omitted source-error reconciliation.
Neither draft is in the public bundle.

The 63,292 rows contain a `group_id` field. This does not establish that every
group represents a patient. Previous exposure records report 27 explicit
test-not-evaluated flags and five missing flags among 32 metadata records.
Earlier experiments used different splits and processed images, so a definitive
cross-version exposure history remains unresolved. The current locked test
was not opened.

## Grade 1–2 error concentrations

These are binary errors at 0.50 on reused development, with reference-grade
denominators. Grade 1 errors are false positives; grade 2 errors are false negatives.

| Source | Grade 1 errors / n | Grade 2 errors / n |
| --- | ---: | ---: |
| APTOS 2019 | 14 / 29 | 8 / 91 |
| EyePACS | 17 / 180 | 140 / 371 |
| EyePACS cropped | 9 / 141 | 102 / 297 |
| MMRDR CFP | 59 / 134 | 49 / 199 |
| Moredataset3 Dataset2 | 13 / 49 | 8 / 42 |
| archive augmented resized V2 | 8 / 16 | 3 / 52 |
| archive DR unified V2 | 6 / 16 | 5 / 51 |

Small subgroups have substantial uncertainty. Source aliases can overlap.
Native resolution, quality and patient identity are not established by the
current pinned CSV. No image-level quality conclusions or new label decisions
were made.

## Overlap and label disagreements

The saved heuristic audit reports 2,535 hash candidates, 2,267 pixel-verified
pairs, and 264 cross-split pairs involving 264 MMRDR development rows. Among
cross-split pairs, 38 disagree on grade and 25 on binary grouping. These are
candidate image matches, not confirmed patient matches or adjudicated errors.
The source paper describes DDR as a CFP source. No automatic relabeling or
new image matching was performed. Resolve lineage and obtain qualified review
before treating these as confirmed duplicates or label errors.

## Reporting guides

Use [CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/),
[STARD-AI](https://www.nature.com/articles/s41591-025-03953-8) and
[TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378) as reporting
guides. No compliance certification or clinical validation is claimed.
