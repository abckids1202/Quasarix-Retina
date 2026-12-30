# D1 · DDR and DeepDRiD fine-tuning

## Prepared data

D1 uses the original verified split, the 366 screened DeepDRiD views and 3,383 screened DDR training images. The resulting split is 56,676 train, 6,616 validation and 6,615 test. All original rows are retained.

DDR supplied 6,835 training images. The audit excluded 575 ungradable/unknown grades, 18 exact duplicates and 2,859 possible overlaps. Added grade counts 0–4 are 1,592 / 179 / 1,274 / 73 / 265. The overlap screen compares raw rotated/flipped pHash variants against prior originals and DeepDRiD. It is conservative and heuristic. Candidate matches were excluded without claiming they are confirmed duplicates. Unknown patient links remain a limitation. DDR validation and test were not added.

Data, intake report and frozen initialization are in `%LOCALAPPDATA%/RetinaBench/d1-data`. The initialization is a copy of D's epoch 3 best-QWK checkpoint. Its SHA-256 is `439ce57aa579cf6a71fa428ed2277b9b83ad9e27851c17c5b6d228a2af4557b7`.

## Start or resume in PowerShell

```powershell
Set-Location "C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_retina_d1.ps1
```

The first launch initializes from D, resets the optimizer and fine-tunes on the new training mix. Backbone learning rate is 0.00003 and head rate is 0.0003 before warmup/cosine scaling. Resolution is 384, batch size 4, maximum 20 epochs and patience 5. A six-hour session guard saves progress. Run the same command after a pause to resume D1's own checkpoint. Keep the frozen initialization and data unchanged.

The launcher checks for another local D or C process. Stop other GPU training before starting. The runner selects the best validation QWK and records macro F1 and accuracy. It never scores the test split.

## Results and comparison

```powershell
$Run = Join-Path $env:LOCALAPPDATA "RetinaBench\efficientnet-d1"
Get-Content "$Run\status.json"
Get-Content "$Run\history.json"
Get-Content "$Run\best_validation.json"
```

Compare with D's epoch 3 validation accuracy 79.47%, QWK 0.7794 and macro F1 58.66%. Inspect grade 1, 3 and 4 recall. D1 changes both data and learning rates, so a difference cannot be attributed to either alone. A matched comparison without the DDR addition is needed to isolate its effect.

## Verification

The dataset manifest and cache were checked by the trainer. The D checkpoint loaded successfully into the D1 architecture on CPU. Python and PowerShell syntax checks passed.

## Review every one or two epochs

The trainer validates after every completed epoch and writes `history.json`. In a second PowerShell window, run the following from the project directory.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Run = Join-Path $env:LOCALAPPDATA 'RetinaBench\efficientnet-d1'
& $Py -u .\scripts\watch_retina_d1.py --run $Run --every 2 --watch
```

Use `--every 1` for each epoch. Omit `--watch` for a snapshot. The watcher reads saved validation metrics and exits when training reports a new pause or completion. Ctrl+C in the watcher stops only the watcher. Training continues independently. If the trainer crashes, the watcher may continue waiting until stopped.

The target is at least 90% five-grade validation accuracy. This is a review target, with no guarantee of reaching it. Review QWK and macro F1 alongside accuracy and inspect per-grade results in `best_validation.json` for the best-QWK checkpoint. D1 selects by QWK with macro F1 as a tie-breaker, so the highest-accuracy epoch can differ. Keep the held-out test split untouched during trial decisions. Repeated validation reviews can overfit the validation set. Checkpoint files are in the run directory, including `latest.pt` and `best_qwk.pt` once available.

## 2026-12-23 review and proposed next trial

At the three-epoch snapshot, validation accuracy was 78.88%, 80.56%, then 77.89%. QWK was 0.8080, 0.8152, then 0.8134. Epoch 2 was the best-QWK checkpoint, with macro F1 63.28%. Grade 1 recall was 37.35%, grade 3 recall 47.18%, and grade 4 recall 67.87%. These values come from `history.json` and `best_validation.json` in the D1 run directory. The run was still active at inspection. No test evaluation was performed.

D1 already fine-tunes ImageNet-pretrained EfficientNet-B0 from D's checkpoint, using a lower backbone learning rate than the head and a two-epoch warmup. Review epochs 4 and 5 before deciding whether to continue. If metrics stall, preserve the best checkpoint and compare one controlled change at a time in a new output directory. Start with a lower-rate continuation or a weighting/objective ablation. If that stalls, compare an alternative pretrained backbone on the same split and budget. These are proposed experiments and have not been launched. Avoid selecting on the held-out test split. Report per-grade and per-source results alongside accuracy and QWK.

The separate [D2 one-epoch continuation](RETINA_D2_RUNBOOK.md) was subsequently launched alongside D1. D1 and D2 have separate output directories and checkpoints. Both share the GPU and may slow down.
