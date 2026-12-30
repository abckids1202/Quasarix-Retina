# Combined five-grade baseline review

Reviewed 15 December 2026. The run is `combined-fivegrade-seed42-20261214-v2` under `artifacts/runs/`. It used ImageNet pretrained ResNet-18, 224-pixel images, batch size 4, AdamW with learning rate 0.0003, seed 42, and inverse-frequency class weights. The target is diabetic retinopathy grade 0–4. This is a research experiment.

## Results

| Metric | Validation, 863 images | Held-out test, 851 images |
| --- | ---: | ---: |
| Accuracy | 72.3% | 70.4% |
| Quadratic weighted kappa (QWK) | 0.8186 | 0.8024 |
| Macro F1 | 0.5748 | 0.5538 |
| Balanced accuracy | 60.0% | 58.2% |
| Mean absolute grade error | 0.380 | 0.407 |

The model classified 599 of 851 test images correctly. Predicting the most frequent test grade for every image would give 53.0% accuracy. QWK gives more weight to larger disagreements between grades. It is not a percentage accuracy. The test set had 84 predictions at least two grades away from the recorded label.

The trainer selected epoch 11 by validation QWK and stopped after four subsequent epochs without improvement. Training loss continued falling from 1.335 at epoch 1 to 0.756 at epoch 15, while validation QWK fluctuated around its earlier best. This suggests diminishing returns and possible overfitting. Validation loss was not saved, so the cause remains uncertain. Runtime was 7.54 hours.

## Where performance differs

| Source | Validation QWK | Test QWK | Test accuracy | Test images |
| --- | ---: | ---: | ---: | ---: |
| APTOS 2019 | 0.8684 | 0.8411 | 76.8% | 513 |
| Moredataset1 | 0.7314 | 0.7313 | 60.7% | 338 |

The validation set contains 524 APTOS and 339 Moredataset1 images. The test set contains 513 APTOS and 338 Moredataset1 images. EyePACS and RetinK appear only in training. The training set contains 50,184 images, including 34,386 grade 0 images. These source and grade differences matter when interpreting the aggregate score. The internal test cannot establish performance at an unseen hospital.

| True grade | Test images | Test recall |
| --- | ---: | ---: |
| 0 | 451 | 84.3% |
| 1 | 90 | 53.3% |
| 2 | 209 | 58.9% |
| 3 | 50 | 26.0% |
| 4 | 51 | 68.6% |

Grade 3 was the weakest class in both splits. In the test set, 13 of 50 were correct, 16 were predicted as grade 2, and 20 as grade 4. One was predicted as grade 0. Small class counts make these estimates uncertain. Review grade 3 examples and labels using development data before changing the model.

## Plan for the expanded experiment

1. **Preserve a comparison set.** Keep the original 851-image test and linked copies out of training if you want to compare future models on it. Its results have now been inspected, so use a new independent dataset for the final assessment. If you choose to train on the old test images, retire that score as a held-out result for the new model.
2. **Audit the expanded pool.** The earlier inventory found about 341,699 labeled candidates. Many are crops, augmented versions, copies, or provisional folder labels. Link known patient and image IDs, exact hashes, and transformed copies before splitting. Review disagreements against original annotations. Keep uncertain labels visible and compare their effect in a separate experiment. Retain the original files and an exclusion log.
3. **Build validation by source.** Include grouped validation examples from each training source where possible. Report QWK, macro F1, grade recall, and confusion matrices per source. Preserve an independent source for final evaluation when available. APTOS has no patient IDs, which limits patient level separation.
4. **Run a controlled baseline.** Start with the current ResNet-18 and a deduplicated, traceable manifest. Compare it with the broader candidate pool on the same development splits. Repeated copies can overweight particular images. Prefer generating modest training augmentations from originals when lineage is known.
5. **Improve grade separation.** Try a learning rate schedule that reduces the rate when validation QWK stalls. Compare the current inverse-frequency weights with milder weights using validation QWK and per-grade recall. Evaluate ordinal prediction or validation-selected grade thresholds as a separate experiment. Keep the final test outside tuning.
6. **Try image preprocessing and resolution.** Compare consistent retinal border cropping and a higher input resolution against the 224-pixel baseline. Higher resolution costs memory and time. On the GTX 1650, start with a smaller batch if needed. Keep the same splits for comparisons.
7. **Train and record the chosen configuration.** Save the manifest hash, settings, checkpoints, source metrics, and runtime. At roughly 237k training rows, the existing batch size would produce around 59k batches per epoch. The expanded runner also has a much larger validation set, so runtime can exceed a simple scaling of this 7.54-hour run.

The existing all-candidate runner retains same-grade exact copies and provisional labels, and creates new splits without preserving the old holdout. Its transformed duplicate audit is incomplete. Review and adjust those choices before using its scores as evidence of generalization. The current results do not support a 98% accuracy claim.

## Reproduce the review

The saved [source metrics](../artifacts/runs/combined-fivegrade-seed42-20261214-v2/evaluation_review/source_metrics.csv), [grade metrics](../artifacts/runs/combined-fivegrade-seed42-20261214-v2/evaluation_review/grade_metrics.csv), and [summary](../artifacts/runs/combined-fivegrade-seed42-20261214-v2/evaluation_review/summary.json) were calculated from the saved prediction CSVs. To summarize another completed run from PowerShell, use the project Python and substitute its directory.

```powershell
& .\.venv-gpu\Scripts\python.exe .\scripts\analyze_fivegrade_run.py `
  --run-dir ".\artifacts\runs\combined-fivegrade-seed42-20261214-v2"
```
