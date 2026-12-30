# RetinaBench project phases

Work through the exit gate for each phase before moving to the next. The order is milestone-based, not calendar-based.

| Phase | Goal | Work | Exit gate |
|---|---|---|---|
| 0 · Scope and permissions | Define a research-only binary grading experiment. | Record the label mapping, dataset roles, terms, intended use, exclusions, and public artifact permissions. | Data and artifact permissions are recorded; no clinical claim is in the product copy. |
| 1 · Data audit | Build a trustworthy development split. | Prepare APTOS, inspect class counts and image dimensions, check decode errors and duplicate hashes, and group by patient when IDs exist. Keep IDRiD out of model selection. | Saved manifests and audit report; split leakage check passes or its limitation is documented. |
| 2 · Baseline | Train the first model yourself. | Compare a majority-class baseline with one ImageNet-pretrained ResNet-18, using 224px inputs and the versioned transforms. Record seed, runtime, memory, and checkpoint metadata. | A reproducible training command produces a checkpoint and validation predictions. |
| 3 · Improvement | Make a small number of controlled changes. | Compare training fractions, then one resolution or crop change at a time. Choose the threshold on validation only; review false negatives and false positives. | Model, transforms, and threshold are frozen with validation metrics and error examples. |
| 4 · External evaluation | Measure transfer to another dataset. | Evaluate the frozen model on IDRiD once. Report sensitivity, specificity, precision, AUROC, AUPRC, confusion counts, confidence intervals, and scored/rejected counts. | Benchmark is reproducible, uncertainty is reported, and any cross-dataset gap is visible. |
| 5 · Research demo | Show what the model saw and where it failed. | Use rights-cleared cases, reference-label reveal, optional Grad-CAM, benchmark, and local inference. Public gallery uses precomputed cases only. | Cases, model version, threshold, overlays, and benchmark agree; the UI makes no clinical recommendation. |
| 6 · Portfolio release | Make the work understandable and repeatable. | Complete README, data card, model card, benchmark, architecture notes, and a short walkthrough. | A new user can follow setup, understand limitations, and reproduce a permitted local inference. |

## Definition of ready

“Ready” means a reproducible research model with a frozen preprocessing path and threshold, an untouched external evaluation, documented errors and uncertainty, and working local inference on an authorized image. It does not mean clinically validated, safe for patient care, or suitable for deployment in a screening workflow.

There is no guaranteed accuracy target. If external performance is weaker than internal performance, publish that difference and inspect the errors instead of tuning on the external set.
