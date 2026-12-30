# D2 · One-epoch lower-rate trial

D2 continues the frozen D1 best-QWK checkpoint with the same EfficientNet-B0, data, objective and validation split. It uses a lower maximum learning rate of 0.0001 for the head and 0.00001 for the backbone. The existing trainer retains its two-epoch warmup, so this one-epoch trial does not reach those maxima. D2 starts a fresh optimizer. It is a preliminary continuation experiment and does not isolate the effect of learning rate from additional training.

## Run and resume

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d2.ps1
```

The launcher freezes the D1 best checkpoint once in `%LOCALAPPDATA%/RetinaBench/d2-init`, records its hash and epoch, and writes D2 to `%LOCALAPPDATA%/RetinaBench/efficientnet-d2-low-lr`. Repeating the command resumes the same trial. The console may display D1 in the trainer banner because D2 reuses that trainer. The output path identifies the run.

D2 may run beside D1 on the same GPU. Both compete for compute, memory and data loading. Expect slower individual runs. If GPU memory runs out, preserve checkpoints and run D2 after D1 stops. Keep the laptop plugged in and monitor temperature and free memory.

## Review

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Run = Join-Path $env:LOCALAPPDATA 'RetinaBench\efficientnet-d2-low-lr'
& $Py .\scripts\watch_retina_d1.py --run $Run --every 1 --watch
```

The watcher needs the D2 output directory to exist. Results appear after validation finishes. Compare accuracy, QWK, macro F1 and per-grade recall with `d2-init/snapshot.json` and D1's history. No held-out test evaluation is performed. The target remains at least 90% five-grade accuracy, with per-grade performance and external validation needed for trustworthiness.

## Checkpoint write failure

If the log reports `iostream stream error`, preserve `latest.pt` and check free space and filesystem health. The trainer writes a temporary file before replacing the last checkpoint. Once the old checkpoint is readable and no D2 process remains, the launcher can resume it. A partial `.tmp` file is not a checkpoint. The cause of a write error can include storage or filesystem problems and needs investigation if it recurs.

## 2026-12-23 handoff

D1 and D2 were stopped at the user's request. D2's readable checkpoint contains 52,000 of 56,676 training images for its first epoch. Run `.\scripts\run_retina_d2.ps1` from the project directory to resume and complete validation. The banner may say D1 and show `seen=52,000`. D2 has no completed validation score yet. Do not launch a second copy while it is running.

The launcher guard checks for the training script and D2 output path together. The read-only watcher may remain open in a second PowerShell window while training starts.

D2 completed with 79.75% validation accuracy, QWK 0.8232 and macro F1 64.00%. See `RETINA_D3_DECISION_PLAN.md` for follow-up experiments. The held-out test was not evaluated.
