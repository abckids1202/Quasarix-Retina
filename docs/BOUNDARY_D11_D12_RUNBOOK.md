# D11 and D12 manual runbook

Read the [decision report](BOUNDARY_D11_D12_DECISION.md) first. D11 is already complete and is NO-GO for scaling. D12 is prepared and smoke-tested, with no pilot training launched. The scripts have no locked-test evaluation entry point.

## Setup

Use the existing GPU environment and pinned local D6 checkpoint, manifest, cache and D11 plan. Keep all previous runs. Run only one GPU trainer at a time.

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Py = (Resolve-Path '.venv-gpu\Scripts\python.exe').Path
$Base = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Man = Join-Path $Base 'binary-v2-manifests'
$Plan = Join-Path $Base 'd11-plan-v1'
$Cache = Join-Path $Base 'd1-data\cache'
$Ckpt = Join-Path $Base 'binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt'
$D6 = Join-Path $Base 'binary-dev-eval-20261225-223737-043\predictions.csv'
$R384 = Join-Path $Base 'd11-fine-384-v1'
$R512 = Join-Path $Base 'd11-fine-512-v1'
```

## Optional smoke test

This verifies pinned inputs and performs disposable forward/backward updates on 32 training images per arm. It does not save a trained model. Use a new report path.

```powershell
& $Py -u scripts/smoke_retina_boundary.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --report "$Base\boundary-smoke-new.json"
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed.' }
```

## Optional D11 reproduction

The original D11 outputs are in `d11-fine-384-v1` and `d11-fine-512-v1`. The existing runner uses the same batch 2, accumulation 4, seed 42, FP32, one-pass recipe recorded in `configs/retina_d11_d12.json`. The smoke validator checks the config and pinned plan. These commands are optional and use separate output folders.

```powershell
$New384 = Join-Path $Base 'd11-384-reproduction-v1'
$New512 = Join-Path $Base 'd11-512-reproduction-v1'
& $Py -u scripts/run_retina_d11.py train --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $New384 --size 384
if ($LASTEXITCODE -ne 0) { throw '384 stopped. Resume with the same command.' }
& $Py -u scripts/run_retina_d11.py train --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $New512 --size 512
if ($LASTEXITCODE -ne 0) { throw '512 stopped. Resume with the same command.' }
```

## Manual D12 pilot

This starts one bounded 384px ordinal pass on the same 2,049 selected training images as the matched D11 binary control. It scores the 6,616 development images only. The runner checks cache hashes before training. The monotonic head produces cumulative logits for grades ≥1, ≥2, ≥3 and ≥4. The binary score is the sigmoid of the ≥2 logit. No clinical threshold is approved.

```powershell
$D12 = Join-Path $Base 'd12-ordinal-384-pilot-v1'
& $Py -u scripts/run_retina_d12.py --manifests $Man --plan $Plan --cache $Cache --checkpoint $Ckpt --output $D12 --confirm-pilot
if ($LASTEXITCODE -ne 0) { throw 'D12 stopped. Preserve the output and rerun the same command to resume.' }
```

The checkpoint is saved at optimizer boundaries and includes optimizer and RNG state. Keep the same code, config and input files when resuming. After completion, rerunning the command reloads the checkpoint and repeats development inference. Outputs contain per-image predictions and should stay local.

## Paired comparison

Run after the D12 pilot finishes. The first comparison uses the matched binary fine384 control. The second compares against the original D6. Reports refuse to overwrite existing files.

```powershell
& $Py scripts/compare_retina_boundary.py --manifests $Man --baseline "$R384\predictions.csv" --candidate "$D12\predictions.csv" --output "$Base\d12-vs-fine384-v1.json"
if ($LASTEXITCODE -ne 0) { throw 'Matched comparison failed.' }
& $Py scripts/compare_retina_boundary.py --manifests $Man --baseline $D6 --candidate "$D12\predictions.csv" --output "$Base\d12-vs-D6-v1.json"
if ($LASTEXITCODE -ne 0) { throw 'D6 comparison failed.' }
```

Review both reports against the gates in the decision report. `GO_FOR_REVIEW` permits a further independent research review only. It does not launch additional training or unlock test data. The check labels are reused development labels and the descriptive matched-specificity thresholds are unsuitable for deployment.

## Completion update · 2026-12-26
D12 completed and is NO-GO for scaling. See the [E strategy](EXPERIMENT_E_DECISION.md) and [paired result](../artifacts/audits/binary-d12-20261226/d12-vs-fine384.json).
