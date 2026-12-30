# Binary D8 and D9 experiments

The research endpoint is grade 0–1 versus grade 2–4. It does not diagnose diabetes or establish that an eye is healthy. Use development data for all decisions. The internal test remains locked.

## D8 grade-boundary sampling

D8 starts from the same pinned D2 initialization as D6 and trains only the binary head for one epoch. Grades 1 and 2 receive twice the sampling probability of other grades. The full trial draws 56,676 rows with replacement, so some images repeat and some are not drawn. It uses unweighted binary cross-entropy, seed 42, batch 4 and gradient accumulation 4. The small matched pilot used 4,096 distinct images per arm without replacement. The full trial and pilot therefore have different sampling policies.

The runner saves optimizer and random state to `latest.pt` at optimizer boundaries. Repeating the exact command resumes it. Preserve the folder and do not run two copies against the same GPU or output. The checkpoint and predictions contain research artifacts. Keep them local.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
& $Py -u .\scripts\train_retina_binary_d8.py `
  --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
  --init "$Base\efficientnet-d2-low-lr\best_qwk.pt" `
  --output "$Base\binary-d8-boundary-full-e1-v1" `
  --batch 4 --accumulate 4 --workers 1
if ($LASTEXITCODE -ne 0) { throw 'D8 stopped. Keep the output and rerun the same command.' }
```

Results include `metrics.json`, `head.pt`, `latest.pt` and development-only `predictions.csv`. Do not change the runner or arguments when resuming. If the run already finished, repeating it reloads the checkpoint and repeats validation.

## D9 frozen DINOv3 probe

D9 is a separate feature-probe experiment, with a frozen DINOv3 Small encoder and a logistic classifier fitted on 4,096 training rows. It evaluates all development rows. It uses 224-pixel model preprocessing specified by the model's processor, and differs from D8 in both backbone and classifier training. Do not interpret it as a matched full-budget comparison. The probe requires authorized local model weights. Review the [official model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and accept its terms if appropriate. The project cannot accept them for you. The script only loads local files and does not request credentials.

After access is approved, install the optional dependency and authenticate in the GPU environment. Never paste a token into the project or logs.

```powershell
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
& $Py -m pip install 'transformers>=4.56,<5'
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$Hf = Join-Path (Split-Path $Py) 'hf.exe'
& $Hf auth login
if ($LASTEXITCODE -ne 0) { throw 'Hugging Face login failed.' }
$Revision = '114c1379950215c8b35dfcd4e90a5c251dde0d32'
& $Hf download facebook/dinov3-vits16-pretrain-lvd1689m --revision $Revision
if ($LASTEXITCODE -ne 0) { throw 'Model download failed. Check access on the model card.' }
$ModelDir = Join-Path $env:USERPROFILE ".cache\huggingface\hub\models--facebook--dinov3-vits16-pretrain-lvd1689m\snapshots\$Revision"
if (-not (Test-Path "$ModelDir\config.json")) { throw 'Set ModelDir to the downloaded snapshot path.' }
```

If your Hugging Face cache is configured elsewhere, use the snapshot directory printed by `hf download`. Verify the repository and revision. First check a small local batch, then run the probe when the GPU is free.

```powershell
& $Py -u .\scripts\probe_retina_binary_d9.py `
  --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
  --model-dir $ModelDir --output "$Base\binary-d9-dino-pilot-v1" --check-only
if ($LASTEXITCODE -ne 0) { throw 'D9 preflight failed.' }
& $Py -u .\scripts\probe_retina_binary_d9.py `
  --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
  --model-dir $ModelDir --output "$Base\binary-d9-dino-pilot-v1"
if ($LASTEXITCODE -ne 0) { throw 'D9 probe failed.' }
```

D9 saves features and its classifier after extraction. It does not resume partial extraction. Its real-model integration remains unverified until an authorized snapshot is available. The recorded snapshot hash is a fingerprint, and the operator must verify model identity.

## D9b public DINOv2 fallback

When DINOv3 access is unavailable, D9b uses the public [Meta DINOv2 Small model](https://huggingface.co/facebook/dinov2-small). This is a separate experiment, with a different encoder. The reviewed revision is `ed25f3a31f01632728cabb09d1542f84ab7b0056`. Its `model.safetensors` SHA-256 is `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.

Run `.\scripts\setup_retina_d9b.ps1` to install isolated dependencies and download missing public model files. Use `-CheckOnly` to verify the existing setup without downloading. The setup uses the GPU environment's existing dependencies and leaves its installed packages unchanged.

The local setup used an isolated dependency directory, leaving the GPU environment unchanged. The following commands assume the downloaded snapshot and dependency directory are already present. If recreating them, use the pinned revision and verify the checksum against the model repository metadata before running.

```powershell
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$ModelDir = Join-Path $Base 'models\dinov2-small-ed25f3a'
$PreviousPythonPath = $env:PYTHONPATH
try {
  $env:PYTHONPATH = Join-Path $Base 'tools\d9-hf-deps-v1'
  & $Py -u .\scripts\probe_retina_binary_d9b.py `
    --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
    --model-dir $ModelDir --output "$Base\binary-d9b-dino-pilot-v1" --check-only
  if ($LASTEXITCODE -ne 0) { throw 'D9b preflight failed.' }
  & $Py -u .\scripts\probe_retina_binary_d9b.py `
    --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
    --model-dir $ModelDir --output "$Base\binary-d9b-dino-pilot-v1"
  if ($LASTEXITCODE -ne 0) { throw 'D9b probe failed.' }
} finally {
  $env:PYTHONPATH = $PreviousPythonPath
}
```

Use a new output directory if the probe already completed. D9b's frozen encoder and logistic classifier use the model's own image processor. The probe is not a matched training-budget comparison with D6 or D8.

## D9c full-frame diagnostic

The default DINOv2 processor resizes and center-crops. D9c retains the same frozen model, 4,096 training rows and classifier recipe, while resizing the entire square frame to 224 by 224. This tests the effect of preprocessing on the probe. It does not recover details lost when the original images were standardized.

```powershell
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$PreviousPythonPath = $env:PYTHONPATH
try {
  $env:PYTHONPATH = Join-Path $Base 'tools\d9-hf-deps-v1'
  & $Py -u .\scripts\probe_retina_binary_d9c.py `
    --manifests "$Base\binary-v2-manifests" --cache "$Base\d1-data\cache" `
    --model-dir "$Base\models\dinov2-small-ed25f3a" --output "$Base\binary-d9c-full-frame-v1"
  if ($LASTEXITCODE -ne 0) { throw 'D9c failed.' }
} finally {
  $env:PYTHONPATH = $PreviousPythonPath
}
```

Both probes require a new output folder and do not resume partial feature extraction.

## Compare saved development predictions

This uses a deterministic known-group calibration/check split within already-reused development data. The intervals omit selection bias and unknown patient links. The command refuses to overwrite an existing report.

```powershell
$Report = Join-Path $Base ('binary-comparison-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
& $Py .\scripts\evaluate_retina_binary_trials.py `
  --manifests "$Base\binary-v2-manifests" `
  --baseline "$Base\binary-dev-eval-20261225-223737-043\predictions.csv" `
  --candidate "D7=$Base\binary-dev-eval-20261226-142929-051\predictions.csv" `
  --candidate "D8=$Base\binary-d8-boundary-full-e1-v1\predictions.csv" `
  --output $Report
```

Add `--candidate "D9=$Base\binary-d9-dino-pilot-v1\predictions.csv"` after a successful D9 run. Compare sensitivity, specificity, accuracy and ROC-AUC together. Keep thresholds provisional. No test inference is performed.

## Further trials

D10 would compare a global view with a small set of local retinal patches against a matched global-only control. Use image-level aggregation, preserve the split, and avoid assigning the image label to every patch. Check original resolution availability first. D11 requires a licensed retinal-pretrained checkpoint and an overlap audit. D12 needs a separately audited unlabeled cohort and a pseudo-label error check. D13 needs verified lesion masks. None is authorized by the D8/D9 results alone.

## 2026-12-26 evidence correction
The saved D9b/D9c probe artifacts identify facebook/dinov2-small at revision ed25f3a31f01632728cabb09d1542f84ab7b0056. The earlier DINOv3 setup section describes an uncompleted alternative. The measured 85.40% / 84.49% results belong to DINOv2. See [boundary decision](BOUNDARY_D11_D12_DECISION.md).
