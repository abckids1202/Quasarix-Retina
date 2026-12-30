# Full selected-dataset training runbook

Last reviewed: 2026-12-14 (Asia/Jakarta)

This runbook trains the five-grade ResNet-18 using the already prepared manifest. It does not retrain the earlier APTOS binary model.

## What this run includes

The prepared manifest is:

`C:\Users\charl\Downloads\Diabetes\prepared_for_training\combined_five_grade_manifest.csv`

Its preparation summary currently reports 51,898 rows: 50,184 train, 863 validation, and 851 held-out test. Sources are APTOS (3,504 rows), EyePACS (35,126), Moredataset1 (2,250), and RetinK/MMRDR-CFP (11,018). Exact duplicate handling excluded 262 rows; there were no unreadable images. See `C:\Users\charl\Downloads\Diabetes\prepared_for_training\preparation_summary.json` and `README.md`.

This is the full **selected, audited manifest**, not every image under `Downloads\Diabetes`. Ambiguous mixed/derived folders and alternate copies are excluded by the preparation script and catalog. No images are deleted. Moredataset1 and RetinK/MMRDR-CFP labels are consumed as supplied; do not interpret the result as clinically validated. The target is five-grade diabetic-retinopathy severity (0–4), not general diabetes diagnosis.

## Step 1 — Use the project directory and GPU environment

Open PowerShell and run:

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".venv-gpu\Scripts\python.exe").Path
```

Use the `.venv-gpu` Python executable and verify CUDA in Step 3 before starting a new run. The system Python and project venv have differed across setup attempts; do not assume they use the same PyTorch build. A run that has already printed `device=cuda` or passed `--require-cuda` is using the GPU.

## Step 2 — Install CUDA-enabled PyTorch into this venv

Remove the CPU-only package, then install the official Windows CUDA 13.0 wheel pair through this venv. The official PyTorch version table lists this `2.14.1` / `0.29.1` CUDA 13.0 command; your NVIDIA driver reports CUDA 13.1. See the [official previous-version install commands](https://pytorch.org/get-started/previous-versions/).

```powershell
# Remove the CPU-only build from this venv first.
& $Py -m pip uninstall -y torch torchvision torchaudio

# Install CUDA-enabled PyTorch and the matching torchvision.
& $Py -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

Then install this project's remaining dependencies:

```powershell
& $Py -m pip install -e .
```

## Step 3 — Confirm CUDA before training

```powershell
& $Py -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert torch.cuda.is_available(), 'CUDA is not available; stop here.'"
```

This laptop has an NVIDIA GeForce GTX 1650 with 4 GB VRAM. Keep other GPU-heavy programs closed. The trainer's batch size of 4 and 224-pixel inputs are a reasonable initial setting; if you see CUDA out-of-memory, start a fresh run with batch size 2 and a new output folder.

## Step 4 — Check the manifest and create a new run folder

The data preparation has already been done. Do **not** rerun it unless the source files or labels changed; rerunning it rewrites the prepared manifest and its reports. Use a new run directory for a fresh training attempt so prior checkpoints and results are not overwritten:

```powershell
$Manifest = "C:\Users\charl\Downloads\Diabetes\prepared_for_training\combined_five_grade_manifest.csv"
$RunDir = "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes\artifacts\runs\combined-fivegrade-seed42-20261214-v2"
$Log = Join-Path $RunDir "console.log"
if (-not (Test-Path -LiteralPath $Manifest)) { throw "Manifest is missing: $Manifest" }
if (-not (Test-Path -LiteralPath $RunDir)) { New-Item -ItemType Directory -Path $RunDir | Out-Null }
$OtherRunFiles = @(Get-ChildItem -LiteralPath $RunDir -Force | Where-Object { $_.PSIsContainer -or $_.Name -ine "console.log" })
if ($OtherRunFiles.Count -gt 0) { throw "Run folder contains model or result artifacts. Choose a new folder or resume the existing run." }
```

## Step 5 — Start a fresh full-manifest run

```powershell
& $Py -u .\train_combined_multiclass.py `
  --manifest $Manifest `
  --output $RunDir `
  --epochs 15 `
  --patience 4 `
  --batch-size 4 `
  --image-size 224 `
  --workers 0 `
  --seed 42 `
  --require-cuda 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE. Keep this run folder and inspect console.log." }
```

Expect an initial ImageNet weight download if those weights are not already cached. Progress prints every 1,000 batches and at the end of each epoch. On this 4 GB laptop GPU, the run can take many hours; use the first completed epoch to estimate the remaining time.

## Step 6 — If Windows restarts or training is interrupted

The trainer now atomically saves `last.pt` after every completed epoch and saves `best.pt` whenever validation QWK improves. If interrupted mid-epoch, resuming repeats that unfinished epoch; it should not restart from epoch 1.

Open PowerShell again and restore the same paths and Python executable:

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
$Py = (Resolve-Path ".venv-gpu\Scripts\python.exe").Path
$Manifest = "C:\Users\charl\Downloads\Diabetes\prepared_for_training\combined_five_grade_manifest.csv"
$RunDir = "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes\artifacts\runs\combined-fivegrade-seed42-20261214-v2"
$Log = Join-Path $RunDir "console.log"
```

Verify the checkpoint exists, then resume with the exact same training settings and add `--resume`:

```powershell
if (-not (Test-Path -LiteralPath (Join-Path $RunDir "last.pt"))) { throw "No epoch checkpoint exists in $RunDir" }
& $Py -u .\train_combined_multiclass.py `
  --manifest $Manifest `
  --output $RunDir `
  --epochs 15 `
  --patience 4 `
  --batch-size 4 `
  --image-size 224 `
  --workers 0 `
  --seed 42 `
  --require-cuda `
  --resume 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "Resume exited with code $LASTEXITCODE. Keep the run folder and inspect console.log." }
```

Resume checks the manifest SHA-256 and training settings. Do not rerun dataset preparation or change these settings inside this run directory. If you want a from-scratch repeat, use a different run directory and omit `--resume`.

## Step 7 — Review saved outputs

When training and final scoring finish, inspect:

- `best.pt` — best validation-QWK checkpoint.
- `last.pt` — latest completed training epoch, retained for recovery.
- `training_history.csv` — per-epoch training loss and validation metrics.
- `validation_metrics.json` and `validation_predictions.csv`.
- `test_metrics.json` and `test_predictions.csv`.
- `run_config.json` — manifest hash, split sizes, settings, GPU, and runtime.
- `console.log` — live progress and any errors.

The script evaluates the held-out test once after model selection. Do not tune the model using those test results and continue calling them a held-out score. Report QWK, per-grade recall, macro-F1, accuracy, and the confusion matrix; accuracy alone hides minority-grade performance. This run's test set is a mixed-source internal split, not independent external validation.

## Step 8 — Reduce restart risk

Keep the laptop plugged in and ventilated. In Windows **Settings → System → Power & battery → Screen and sleep**, set sleep to **Never while plugged in** for the run. Check available disk space before training; the checkpoints include optimizer state and need substantially more space than a single `best.pt`. A restart can still interrupt an epoch, but the last completed epoch checkpoint remains available.
