# Scratch CNN recovery on Kaggle

## Runs on 2026-12-18

Experiment A's original output could not be attached as a kernel source. Its recovered checkpoint was uploaded to the private [checkpoint dataset](https://www.kaggle.com/datasets/mathwithmatt/retina-scratch-a-384-checkpoint). A resumes after 12 completed epochs and 8,000 images of epoch 13. B starts from random initialization.

- [A, 384×384](https://www.kaggle.com/code/mathwithmatt/retina-scratch-a-384-guarded-3)
- [B, 512×512](https://www.kaggle.com/code/mathwithmatt/retina-scratch-b-512-guarded-3)

Both were reported RUNNING at the last status check. This includes image staging and does not establish that training batches have started. Kaggle may queue GPU resources. Check the notebook logs for the actual resume and training messages.

## Check status in PowerShell

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Kaggle = Join-Path (Split-Path $Py) "kaggle.exe"
$Owner = "mathwithmatt"
& $Kaggle kernels status "$Owner/retina-scratch-a-384-guarded-3"
& $Kaggle kernels status "$Owner/retina-scratch-b-512-guarded-3"
```

## Checkpoints and continuation

Each notebook stages and verifies the dataset and then runs up to 45 minutes of training before saving and pausing. Setup time is additional. Check status.json in the saved notebook output. A paused session needs another run. Completed means the epoch limit or early stopping was reached. Held-out test data remain unscored.

A's original source kernel could not be attached. If a later saved notebook output is also rejected as a kernel source, download its output with the Kaggle CLI and package the matching latest.pt and best_qwk.pt with scripts/package_retina_scratch_checkpoint.py. Upload that bundle privately before configuring the next notebook with --checkpoint-dataset. The packaging script verifies the matching pair and writes checksums. Use a new dataset slug if one already exists and update dataset-metadata.json before uploading.

For an accepted previous kernel output, configure a fresh tag with the script below. Replace the previous slug with the latest successfully saved run. Confirm the resume message in the logs. For B, the runner can start fresh if no prior output is attached, so check the resume message before relying on it.

```powershell
& $Py .\scripts\configure_retina_guarded_kaggle.py --experiment A --owner $Owner --dataset "$Owner/retina-phase6-private" --tag guarded-4 --previous-kernel "$Owner/retina-scratch-a-384-guarded-3"
& $Kaggle kernels push -p .\kaggle\scratch_a_guarded --accelerator NvidiaTeslaT4 -t 39600
```

## Local files

The original A checkpoint bundle is in %LOCALAPPDATA%\RetinaBench\scratch-a-384-checkpoint-20261218. The notebook embeds the original runner bytes to preserve the checkpoint signature. The build script is scripts/build_retina_guarded_notebooks.py. Do not edit the frozen runner when resuming. The notebooks were validated locally. Kaggle training progress must be confirmed from the remote logs.

The original failed run stopped after roughly two hours. Its logs lacked the child traceback, so the cause is unknown. Its best validation QWK was 0.6259, macro F1 0.4475 and accuracy 71.13%. The old guarded-2 run failed at preflight because the checkpoint source was absent.
