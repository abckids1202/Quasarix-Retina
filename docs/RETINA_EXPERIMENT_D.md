# Experiment D

EfficientNet-B0 starts with torchvision ImageNet-1K weights and a new five-grade head. The runner fine-tunes the whole network on the verified Phase 5 split. Validation QWK selects the best checkpoint. The test split is never scored by this runner.

## Start or resume

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d.ps1
```

The first run downloads the ImageNet weights. Subsequent launches reuse the checkpoint in %LOCALAPPDATA%\RetinaBench\efficientnet-b0-d. The default session guard is six hours of training. Use the same command after a pause. Early stopping or 20 epochs ends the run.

For a shorter session use ` .\scripts\run_retina_d.ps1 -SessionHours 0.75` without the leading space. Keep the output folder and prepared cache intact. Avoid running C and D simultaneously on the laptop GPU.

## Results

```powershell
$Run = Join-Path $env:LOCALAPPDATA "RetinaBench\efficientnet-b0-d"
Get-Content "$Run\status.json"
Get-Content "$Run\history.json"
Get-Content "$Run\best_validation.json"
```

These are internal validation results. Compare accuracy, QWK, macro F1 and per-grade recall. Clinical use requires independent patient-level testing and clinical review. The runner was syntax-checked locally. Full GPU training has not been verified.
