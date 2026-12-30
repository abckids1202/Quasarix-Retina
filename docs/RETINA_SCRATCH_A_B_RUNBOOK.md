# Scratch CNN · 384 vs 512

## Finished run review

The supplied Phase 6 notebook log reports one final test evaluation. It selected
epoch 17 by validation QWK. Epochs 18–20 had QWK 0.7950, 0.7931 and 0.7944,
respectively. The selected validation QWK was 0.8020. The test results were
76.99% accuracy, 0.8003 QWK and 58.92% macro F1 on 6,615 images.

| Grade | Test precision | Test recall | Test F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 88.45% | 90.41% | 89.42% | 4,422 |
| 1 | 30.93% | 33.45% | 32.14% | 565 |
| 2 | 61.58% | 55.67% | 58.48% | 1,103 |
| 3 | 46.86% | 45.16% | 46.00% | 248 |
| 4 | 72.58% | 64.98% | 68.57% | 277 |

The confusion matrix has true grades on rows and predictions on columns.
Of 565 grade-1 images, 266 were predicted as grade 0 and 106 as grade 2.
Of 248 grade-3 images, 103 were predicted as grade 2. The majority-only
accuracy is approximately 66.85%. The source log includes an unrelated DDR
analysis after the finished report; it was excluded from this review.

The previous model was ResNet-18 initialized from ImageNet weights in Phase 5
and resumed in Kaggle. The new experiments use a custom plain CNN with random
initialization. No pretrained weights, ResNet, or downloaded model are used.

The review is stored in
`artifacts/audits/retina-phase7-review-20261218/finished_run_review.json`.
The analysis reads the supplied report only. It does not run the model again.

## Experiment design

| Setting | A | B |
|---|---|---|
| Input size | 384×384 | 512×512 |
| Model | Custom plain CNN | Same custom CNN |
| Initialization | Random, seed 42 | Random, seed 42 |
| Batch / workers | 16 / 4 | 16 / 4 |
| Maximum epochs / patience | 30 / 7 | 30 / 7 |
| Optimizer | AdamW, cosine schedule | Same |
| Selection | Validation QWK | Same |

Both use the same 52,927 training and 6,616 validation rows. The 6,615 test
rows are never evaluated by these notebooks. Data extraction verifies their
hashes for bundle integrity. Training uses FP16 on CUDA with gradient scaling
and FP32 validation. The CNN uses inverse-square-root class weights and a
smoothed classification loss plus an ordinal loss. Augmentations are limited to
horizontal flips and mild brightness/contrast jitter on training images.

The A/B comparison isolates input resolution within this architecture.
Comparison with the older pretrained ResNet-18 also changes architecture,
initialization and training recipe. Some source images were already resized,
so larger inputs cannot restore lost detail. Results and runtime are unknown.

## Run on Kaggle

The notebooks reuse the existing private Phase 6 dataset. No image re-upload is
needed if that dataset is still available. Run one notebook at a time to
conserve GPU quota.

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Kaggle = Join-Path (Split-Path $Py) "kaggle.exe"
$Prior = Get-Content ".\kaggle\kernel-metadata.json" -Raw | ConvertFrom-Json
$Owner = $Prior.id.Split('/')[0]
$Dataset = $Prior.dataset_sources[0]
& $Py .\scripts\configure_retina_scratch_kaggle.py --owner $Owner --dataset $Dataset
if ($LASTEXITCODE -ne 0) { throw "Configuration failed" }
```

Start A, then check its status.

```powershell
& $Kaggle kernels push -p .\kaggle\scratch_a --accelerator NvidiaTeslaT4 -t 39600
& $Kaggle kernels status "$Owner/retina-scratch-a-384"
```

After A completes or pauses and its outputs are saved, start B when quota
allows.

```powershell
& $Kaggle kernels push -p .\kaggle\scratch_b --accelerator NvidiaTeslaT4 -t 39600
& $Kaggle kernels status "$Owner/retina-scratch-b-512"
```

The notebook outputs include `latest.pt`, `best_qwk.pt`,
`best_validation.json`, `history.json`, and `status.json` in
`scratch_A_384` or `scratch_B_512`. Each notebook embeds the runner and
requires two CUDA devices. The runner saves every 500 batches and each epoch.
The eight-hour training guard returns normally so Kaggle can save the version.
Hard termination can lose unsaved working files.

## Resume a paused experiment

Wait for the committed notebook version to finish and verify its output contains
both checkpoints. Attach that notebook output to a distinct new private
notebook. For example, to resume A:

```powershell
& $Py .\scripts\configure_retina_scratch_kaggle.py --owner $Owner --dataset $Dataset `
  --resume-a "$Owner/retina-scratch-a-384"
& $Kaggle kernels push -p .\kaggle\scratch_a --accelerator NvidiaTeslaT4 -t 39600
& $Kaggle kernels status "$Owner/retina-scratch-a-384-resume-2"
```

For B use `--resume-b "$Owner/retina-scratch-b-512"` and push
`scratch_b`. For another pause, supply the latest notebook slug and a new
`--resume-tag resume-3`. The runner verifies the manifest and settings before
resuming. Keep the same notebook code and settings for a resumed experiment.

## Retrieve and compare

```powershell
& $Kaggle kernels output "$Owner/retina-scratch-a-384" -p ".\artifacts\runs\scratch_a"
& $Kaggle kernels output "$Owner/retina-scratch-b-512" -p ".\artifacts\runs\scratch_b"
```

Use the actual resumed slug if applicable. Compare best validation QWK, macro
F1, per-grade recall and per-source metrics. Review training curves and
compute time. Choose the configuration using validation only. The original
test split has already been evaluated. Obtain a genuinely independent,
patient-separated dataset for a new final evaluation after choices are frozen.
Unknown patient IDs and possible source overlap limit the existing split.
Research use only.

## Labeled dataset references

- [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/data)
  contains `train.csv` with five-grade labels. Already used in this project.
- [EyePACS competition](https://www.kaggle.com/c/diabetic-retinopathy-detection/data)
  provides `trainLabels.csv`. Already used in this project.
- [IDRiD grading mirror](https://www.kaggle.com/datasets/mariaherrerot/idrid-dataset)
  is a candidate for expert-graded DR images. Check the disease-grading CSVs,
  image correspondence, terms and overlap before use.
- [MESSIDOR-2 DR Grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades)
  provides adjudicated grade and gradability labels. Obtain matching fundus
  images separately if needed and exclude ungradable rows from five-grade scoring.

Kaggle mirrors can change. Verify contents and terms at download time. A mirror
does not establish independence from the existing dataset. Keep any intended
external holdout out of training and audit cross-source duplicates.

## Local checks

```powershell
& $Py -m unittest discover -s tests -p test_retina_scratch.py -v
& $Py .\scripts\build_retina_scratch_notebooks.py
```

The synthetic test checks training, resume and test isolation. Notebook
structure and embedded code were validated locally. Actual T4 ×2 training
and accuracy remain to be measured on Kaggle.
