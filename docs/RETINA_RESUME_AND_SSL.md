# Resume A/B and prepare self-supervised training

## Resume the existing Kaggle experiments

A has 18 completed epochs and 37,232 images processed in the next epoch. B has 5 completed epochs and 35,696 images processed in the next epoch. Both saved checkpoints include optimizer state.

Private upload bundles and notebooks have been prepared locally. Run these commands to upload the checkpoints to your Kaggle account. Uploads are private by default. Check that both datasets report ready before pushing the notebooks.

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Kaggle = Join-Path (Split-Path $Py) "kaggle.exe"
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
& $Kaggle datasets create -p (Join-Path $Base "resume-a-384-4") -t
& $Kaggle datasets create -p (Join-Path $Base "resume-b-512-4") -t
& $Kaggle datasets status "mathwithmatt/retina-scratch-a-384-resume-4"
& $Kaggle datasets status "mathwithmatt/retina-scratch-b-512-resume-4"
```

Once both are ready, launch the two sessions.

```powershell
& $Kaggle kernels push -p .\kaggle\scratch_a_resume4 --accelerator NvidiaTeslaT4 -t 39600
& $Kaggle kernels push -p .\kaggle\scratch_b_resume4 --accelerator NvidiaTeslaT4 -t 39600
& $Kaggle kernels status "mathwithmatt/retina-scratch-a-384-resume-4"
& $Kaggle kernels status "mathwithmatt/retina-scratch-b-512-resume-4"
```

The notebooks require the matching checkpoint and pause after about 45 minutes of training. Staging takes additional time. Download each saved notebook output before preparing another resume. Avoid creating duplicate datasets or pushing duplicate runs. Kaggle may queue jobs or limit GPU usage.

## Local self-supervised preparation

The prepared directory is %LOCALAPPDATA%\RetinaBench\ssl-prepared-4. Its ssl_train.csv contains the 52,927 verified training images. The 6,616 validation and 6,615 test images are excluded from SSL. The cache uses hard links where supported and copies otherwise. It contains a separate labeled manifest for supervised fine-tuning.

The original audit quarantined 199,180 of 265,342 candidate rows. The 388,134-image inventory includes other files and possible repeated images. These figures are not a count of independent unlabeled patients. Keep originals. Additional unlabeled data require provenance, modality and quality checks, duplicate and patient overlap checks against locked validation/test groups, and documented approval before being added to the SSL CSV. Never convert uncertain grades into ground truth. Some archives may repeat existing images.

## Local SSL experiment

This is a new experiment using a randomly initialized custom CNN and contrastive learning. It has not been validated on your GPU. Start with a short run before committing to a long one.

```powershell
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
$Prepared = Join-Path $Base "ssl-prepared-4"
$SslRun = Join-Path $Base "ssl-trial-4"
& $Py -u .\scripts\pretrain_retina_ssl.py --manifest "$Prepared\ssl_train.csv" --output $SslRun --epochs 2 --batch 8 --size 224 --workers 2
```

To resume that same run, repeat the command with --resume. The SSL script saves at epoch boundaries. An interruption loses work since the last completed epoch. Epoch count and batch size must remain unchanged on resume. The resulting encoder.pt can initialize a new supervised model.

```powershell
$FineRun = Join-Path $Base "ssl-finetune-trial-4"
& $Py -u .\scripts\train_retina_ssl_finetune.py --data "$Prepared\data" --cache "$Prepared\cache" --encoder-init "$SslRun\encoder.pt" --output $FineRun --size 384 --batch 4 --workers 2 --epochs 20 --patience 5 --session-hours 0.75
```

The fine-tuner automatically resumes from latest.pt in the same output folder. Keep all settings and encoder-init unchanged. It evaluates validation only. Compare validation QWK, macro F1 and per-grade recall against A/B. Use a separate output folder for each new experiment. The trial is a pipeline check. For a longer SSL run use a new output folder and an explicit larger --epochs value.

Full 300k+ training is not cleared. The added images need a cross-source patient and duplicate audit, including possible overlap with validation/test. Unknown patient identity remains a limitation. The SSL code accepts additional approved training-only rows in the same CSV schema. Review the evidence behind each overlap_audit_id before adding them. For remote SSL, upload only approved data privately and adapt paths to the remote mount. This local SSL script is not yet a Kaggle notebook.

These scripts do not establish clinical reliability. Reserve independent patient-level external validation and assess referral sensitivity, specificity, ungradable images and subgroup performance. Do not repeatedly tune against the held-out test set.
