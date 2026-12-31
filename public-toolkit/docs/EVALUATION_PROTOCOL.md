# External evaluation protocol · proposed, approval required

No external cohort is approved or evaluated. Freeze the cohort and protocol
before inference. Keep the internal locked test inaccessible.

## Candidate review

| Candidate | Access and provenance | Decision |
| --- | --- | --- |
| [IDRiD](https://idrid.grand-challenge.org/Data/) | Provider describes 516 expert-graded images and CC BY 4.0. The paper describes 413/103 partitions. Patient grouping and overlap with prior work need confirmation. | First candidate for an audit only |
| [Messidor-2](https://www.adcis.net/en/third-party/messidor2/) and [Google grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) | Paired eyes, research/educational terms; reconcile grade definition and original Messidor overlap. | Pending terms and lineage review |
| [mBRSET](https://physionet.org/content/mbrset/1.0/) | 5,164 images from 1,291 patients. Credentialed access and DUA required. Review grading compatibility. | Pending authorized access |

No download or inference is authorized by this protocol. Name absence in prior
manifests cannot establish independence. Review exact and near-duplicate
lineage, patient grouping, source terms and prior exposure before approval.
If independence cannot be established, label results exploratory.

## Prespecification

Use D6-B1 ONNX SHA-256
`123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`,
384px pinned preprocessing and threshold 0.50. Include authorized gradable
color fundus images with an image-level compatible 0–4 reference standard.
Exclude unreadable, ungradable, missing or ambiguous labels and unresolved
overlap. Record every exclusion and the submitted, eligible, scored and
labeled denominators. No post hoc regrading or threshold tuning.

Primary measures are sensitivity and specificity with 95% intervals, using
patient-group resampling when reliable IDs exist. Report accuracy, balanced
accuracy, ROC-AUC, average precision, confusion counts, grade/source errors,
coverage and Brier score as secondary measures. Prespecify 5,000 bootstrap
draws and seed 42 for a future approved analysis. Report undefined estimates
and missing group IDs explicitly. Use patient-level split and resampling;
without patient IDs, patient-independent uncertainty is unavailable.

Obtain explicit approval for the cohort and protocol before running inference.
Run once, retain hashes and the complete report, and record deviations.
The CLI supports `--draws 5000` for accuracy, sensitivity, specificity and
balanced accuracy group intervals. The browser uses 500 draws. The external
analysis still requires cohort approval and verification of patient grouping.

## Toolkit interpretation

The browser and CLI use the same binary definition and score threshold rule
(`score >= threshold`). Average precision is stepwise, not trapezoidal PR area.
Reliability bins are ten equal-width score bins; ECE is the sample-weighted
absolute difference between mean score and observed positive fraction per bin.
ECE depends on binning and sample composition. Raw scores are not validated
probabilities. Subgroup intervals resample declared groups within each subgroup
with at most 200 draws; these descriptive intervals can be unstable for small
groups. Without complete grouping, intervals are unavailable. A group need not
represent a patient.

Optional `sha256` and `pixel_sha256` columns are user-declared hashes. The tool
reports repeated values, split crossings and grade/binary disagreements without
changing any labels. It does not inspect images or detect near duplicates.
Missing split metadata prevents a complete split-overlap audit.
