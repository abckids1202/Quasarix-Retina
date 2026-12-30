# D3 · Proposed next experiments

## Evidence from D2

The completed D2 trial scored 79.75% validation accuracy, QWK 0.8232 and macro F1 64.00%. Its frozen starting point, D1 epoch 2, scored 80.56%, QWK 0.8152 and macro F1 63.28%. D1's best-QWK epoch 4 scored 79.07%, QWK 0.8181 and macro F1 63.56%. These are validation results from the saved run histories and best-validation reports. No held-out test evaluation was performed.

D2 recall by grade was 91.54%, 46.55%, 56.66%, 54.44% and 73.65%. Its training set contains 37,102 / 4,745 / 10,172 / 2,140 / 2,517 images for grades 0–4. These are image counts, not independent patient counts.

## Proposed sequence

1. Audit label provenance and duplicate lineage, particularly EyePACS and cropped EyePACS and archives whose names suggest augmentation. Confirm patient and image groups across splits where identifiers exist. Review an authorized sample of the largest confusion pairs with a qualified grader if available.
2. Compare a one- or two-epoch unweighted-loss trial against the existing weighted objective, starting from the same frozen D1 checkpoint with the same schedule and seed. Change only the weighting first. Compare accuracy, QWK, macro F1 and all grade recalls. Save each run separately.
3. If useful, compare standard cross-entropy with the ordinal term in a separate trial. Inspect validation probabilities and evaluate decision rules on a designated tuning subset. Previously viewed validation data remain development data. Retain the held-out test for final evaluation.
4. If progress stalls, compare 384 and 512 input resolution using the existing cache and the same initialization and budget. Compare a pretrained alternative backbone under matched conditions if resources permit. Record runtime and memory.
5. Consider genuinely new, independently graded examples of grades 1 and 3. Check licensing, patient grouping, grading scale, and overlap before intake. Reserve an independent dataset for external evaluation where feasible.

The 90% target remains unverified. Accuracy alone cannot establish clinical reliability. The project grades signs of diabetic retinopathy in fundus images and does not diagnose diabetes.

## Candidate sources

- [FGADR official access and research terms](https://github.com/csyizhou/FGADR) describes 1,842 segmentation-set images and non-commercial research restrictions. Its separate 1,000-image grade set is not released in the referenced version.
- [Messidor-2 image access](https://www.adcis.net/en/third-party/messidor2/) and [Google Brain adjudicated grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) are separate resources. Verify terms, image joins and grade definitions.
- [IDRiD data](https://idrid.grand-challenge.org/Data/) describes 516 graded images, with an official 413/103 split. Check whether existing archives already contain them.

These sources are candidates only. No new images were downloaded or training launched for this plan.

## Follow-up · Grade-focused sources

The local Messidor-2 CSV contains 270 grade-1, 347 grade-2, 75 grade-3 and 35 grade-4 gradable rows. The two archive copies are identical and lack images in those folders. No matching filename stems were found under Downloads/Diabetes. Obtain the authorized images separately and check overlap before use.

[IDRiD](https://idrid.grand-challenge.org/Data/) contains 516 graded images. Published counts for grades 0–4 are 168 / 25 / 168 / 93 / 62. [SUSTech-SYSU](https://github.com/llmir/The-SUSTech-SYSU-dataset-for-automated-exudate-detection-and-diabetic-retinopathy-grading) provides several grading protocols. The paper reports 631 / 24 / 382 / 78 / 43 for stages 0–4 and 61 category-5 images with laser scars. Verify the protocol and category-5 handling before any mapping. [FGADR](https://github.com/csyizhou/FGADR) has research-use restrictions and requires separate access. The local FGADR folder is documentation only. All candidates require an overlap and licensing review.
