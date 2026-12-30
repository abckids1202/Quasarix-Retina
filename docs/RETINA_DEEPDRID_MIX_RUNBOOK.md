# DeepDRiD mixed-data trial

## Prepared data

The separate mix at `%LOCALAPPDATA%/RetinaBench/deepdrid-mix-1` retains all 66,158 original split rows and adds 366 regular-fundus training views from DeepDRiD. Added grades 0–4 are 126, 46, 78, 84 and 32. These are views, not necessarily unique patients.

The official training CSV supplies left- and right-eye grades. The preparation script matches each view's laterality to its eye grade and excludes quality 0 and ungradable grades. A grade is shared by the views of the same eye, which introduces some label uncertainty. Patient grades are not used as image labels.

Of 1,200 input views, 631 failed the quality/grade filter and 203 belonged to patients flagged by a conservative overlap screen. The screen compares rotated/flipped raw pHashes against original hashes in the earlier audit. It can miss transformed duplicates and unknown patient links. The original validation and test rows are unchanged. The DeepDRiD validation and challenge evaluation folders were excluded.

See `intake_report.json` in the mix directory. The original data and D checkpoint remain intact. DDR is excluded until the complete archive is available and audited.

## Start or resume

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_deepdrid_mix.ps1
```

This starts a new EfficientNet-B0 ImageNet-initialized experiment using the mixed training set. It keeps D's 384px, batch 4, 20-epoch and patience 5 settings. It does not load D's trained checkpoint. Repeating the command resumes the new experiment from its own latest checkpoint. Each session pauses after approximately six hours of training.

Do not run other local training on the same GPU at the same time. The launcher checks for the existing D and C runners. Do not change the manifest or runner while resuming.

## Results

```powershell
$Run = Join-Path $env:LOCALAPPDATA "RetinaBench\efficientnet-deepdrid-mix-1"
Get-Content "$Run\status.json"
Get-Content "$Run\history.json"
Get-Content "$Run\best_validation.json"
```

Compare the same validation split against D's best QWK of 0.7794, accuracy 79.47% and macro F1 58.66%. Examine grade 1 and 3 recall. One run cannot establish that the added data caused an improvement. The held-out test is not scored by the trainer.

## Rebuild

Use a new output directory. The script refuses to overwrite an existing mix.

```powershell
$Py = (Resolve-Path ".\.venv-gpu\Scripts\python.exe").Path
$Base = Join-Path $env:LOCALAPPDATA "RetinaBench"
& $Py -u .\scripts\prepare_deepdrid_mix.py --deep "C:\Users\charl\Downloads\Diabetes\DeepDRiD-1.1\DeepDRiD-1.1" --base "$Base\ssl-prepared-4" --output "$Base\deepdrid-mix-2"
```

The launcher uses mix 1. A rebuilt mix needs a matching launcher path and a new output directory. Verify source terms before using images in a distributed application.
