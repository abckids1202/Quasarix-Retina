# RetinaBench

## Quasarix Retina V1

Local research workstation with a frozen D6 model, interactive evidence and error exploration, labeled batch evaluation and reproducible exports.

```powershell
.\scripts\start_quasarix.ps1
```

Open http://127.0.0.1:8000. See the [portfolio case study](docs/PORTFOLIO_CASE_STUDY.md), [QA report](docs/QA_REPORT.md), [demo recording](docs/videos/quasarix-v1-demo.webm) and [runbook](docs/QUASARIX_RUNBOOK.md).

**Research only.** Results are from reused development data. Independent validation remains pending. The workstation is unsuitable for clinical decisions.

**Quasarix Retina local evaluation workstation** · [Windows launch and evaluation runbook](docs/QUASARIX_RUNBOOK.md). The prior training and Android work remains available as historical research.

The ongoing research history, decisions and experiment results are recorded in [Project Journey](docs/PROJECT_JOURNEY.md).

**Current binary experiment** · [PowerShell D5/D6 runbook](docs/BINARY_TRAINING_RUNBOOK.md) and [evaluation report](docs/EVALUATION_REPORT.md). D6 completed with 91.67% development accuracy and 78.69% sensitivity. Independent evaluation remains pending. The older ResNet app workflow below remains a separate prototype.

RetinaBench is a research and portfolio project for classifying gradable retinal fundus photographs into **grades 0–1** or **grades 2–4** for diabetic retinopathy severity. It is designed to make the experiment inspectable: data splits, training configuration, threshold selection, external results, and failure cases are all recorded.

**Research use only.** This project is not a medical device and must not be used to diagnose, screen, triage, or recommend treatment. A score is not a calibrated probability or a clinical result. A low score does not mean “healthy.”

## Project phases

The detailed milestones and exit gates are in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md). The data flow and local/public boundary are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The short path is:

1. Record dataset terms and project scope.
2. Prepare and audit APTOS; keep IDRiD separate for external evaluation.
3. Train the ResNet-18 baseline yourself.
4. Select the threshold on validation data, freeze the model, then evaluate once on IDRiD.
5. Run the local inference API and add only rights-cleared cases to the sample gallery.

The repository intentionally contains no retinal photographs, trained checkpoint, or benchmark numbers. Those appear only after you add authorized data and run the pipeline.

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer for the web interface
- A GPU is optional. The default 224px image size and batch size of 4 are a conservative starting point for a 4 GB GPU; CPU training is possible but slower.
- If you want CUDA acceleration, install the PyTorch build that matches your CUDA/driver setup using the [official PyTorch selector](https://pytorch.org/get-started/locally/) before installing this project.

## Set up on Windows

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The first pretrained training run may download the ResNet-18 ImageNet weights through torchvision. To train without that download, set `pretrained: false` in `configs/default.yaml`.

## Data access and preparation

Download datasets yourself from their official sources. Do not commit original images, labels, private dataset manifests, or checkpoints. Dataset access does not automatically grant permission to republish images or trained artifacts.

- [APTOS 2019 competition data and rules](https://www.kaggle.com/c/aptos2019-blindness-detection/data): use only under the accepted competition rules. Do not put APTOS images in the public gallery or repository.
- [IDRiD data and license](https://idrid.grand-challenge.org/Data/): the official page describes the grading and annotation files and states CC BY 4.0. Attribute displayed IDRiD examples and preserve the dataset citation.
- Keep local downloads under `data/local/`; that directory is ignored by Git.
- The expected local layout and manifest columns are in [data/manifests/README.md](data/manifests/README.md).

Create an APTOS manifest and a validation split:

```powershell
python -m retina_bench.cli prepare-aptos `
  --labels data/local/aptos/train.csv `
  --images data/local/aptos/train_images `
  --output data/manifests/aptos.csv

python -m retina_bench.cli split `
  --manifest data/manifests/aptos.csv `
  --source aptos `
  --output data/manifests/aptos-split.csv
```

Prepare the two official IDRiD grading partitions as external data. Adjust the paths to match your downloaded archive:

```powershell
python -m retina_bench.cli prepare-idrid `
  --train-labels "data/local/idrid/IDRiD_Disease Grading_Training Labels.csv" `
  --train-images data/local/idrid/TrainingSet `
  --test-labels "data/local/idrid/IDRiD_Disease Grading_Testing Labels.csv" `
  --test-images data/local/idrid/TestingSet `
  --output data/manifests/idrid-external.csv

python -m retina_bench.cli merge `
  --manifests data/manifests/aptos-split.csv data/manifests/idrid-external.csv `
  --output data/manifests/combined.csv

python -m retina_bench.cli audit `
  --manifest data/manifests/combined.csv `
  --report artifacts/data-audit.json
```

Do not use IDRiD results to select preprocessing, model settings, or the threshold. The external evaluation command requires the model checkpoint created after that choice is frozen.

## Train and evaluate

For the prepared full five-grade experiment, follow the [30-hour training runbook](docs/FULL_TRAINING_30H_RUNBOOK.md). The PowerShell runner is `scripts/run_full_training.ps1`. The runbook explains the grouped split, label weights and accuracy target.

For the local **five-grade (0–4) combined-dataset experiment** using the downloads under `C:\Users\charl\Downloads\Diabetes`, use [the all-candidate training runbook](docs/ALL_CANDIDATE_TRAINING_RUNBOOK.md) and `scripts/run_all_candidate_experiment.ps1`. This is a separate pipeline from the binary CLI workflow below. It preserves source images, builds a separate candidate manifest, records label provenance and exclusions, and can resume training from epoch checkpoints. The broader candidate pool includes duplicates and provisional folder/source labels; review its preparation summary before training.

```powershell
python -m retina_bench.cli train `
  --manifest data/manifests/combined.csv `
  --config configs/default.yaml `
  --run-dir artifacts/runs/baseline

python -m retina_bench.cli evaluate `
  --manifest data/manifests/combined.csv `
  --checkpoint artifacts/runs/baseline/best.pt `
  --split external `
  --output artifacts/benchmark-idrid.json
```

For the learning curve, run the same configuration against three training fractions. Every run uses the same validation split:

```powershell
python -m retina_bench.cli train --manifest data/manifests/combined.csv --config configs/default.yaml --run-dir artifacts/runs/fraction-25 --train-fraction 0.25
python -m retina_bench.cli train --manifest data/manifests/combined.csv --config configs/default.yaml --run-dir artifacts/runs/fraction-50 --train-fraction 0.50
python -m retina_bench.cli train --manifest data/manifests/combined.csv --config configs/default.yaml --run-dir artifacts/runs/fraction-100 --train-fraction 1.00
python -m retina_bench.cli learning-curve --runs artifacts/runs/fraction-25 artifacts/runs/fraction-50 artifacts/runs/fraction-100 --output artifacts/learning-curve.png
```

Each training run records a majority-class baseline beside its model metrics.

The model predicts whether a photo is in grade group 2–4. The threshold is selected on the validation split using Youden’s J statistic, then stored with the checkpoint. Evaluation reports sensitivity, specificity, precision, AUROC, AUPRC, confusion counts, confidence intervals, and scored sample counts. When patient identifiers exist, confidence intervals use patient-level bootstrap resampling; otherwise the report labels its intervals as image-level.

## Run local inference

Point the API at a checkpoint you trained. It keeps uploads in memory and does not save them:

```powershell
$env:RETINABENCH_CHECKPOINT = "artifacts/runs/baseline/best.pt"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API exposes `GET /api/model-info` and `POST /api/research/predict`. Invalid, unreadable, blank, or oversized images are rejected as **Not scored**. These checks do not verify that an image is a retinal fundus photograph or assess clinical image quality.

## Prepare the public gallery

The gallery starts empty. After external evaluation and a separate rights check, export only a chosen IDRiD case. The command verifies that the image path is in the IDRiD `external` manifest split and records its attribution:

```powershell
python -m retina_bench.cli export-case `
  --manifest data/manifests/combined.csv `
  --image "data/local/idrid/TestingSet/IDRiD_001.jpg" `
  --checkpoint artifacts/runs/baseline/best.pt `
  --case-id idrid-example-001 `
  --license "CC BY 4.0" `
  --benchmark artifacts/benchmark-idrid.json `
  --attribution "Porwal et al., Indian Diabetic Retinopathy Image Dataset (IDRiD), IEEE DataPort, 2018"
```

It saves the original, precomputed prediction, and Grad-CAM overlay under `web/public/cases/`, then appends the case to the public gallery manifest. Review `docs/CASE_GALLERY.md` and the dataset terms before publishing. Never export APTOS cases.

After evaluation, sync the public-safe benchmark and project statuses:

```powershell
python -m retina_bench.cli sync-site `
  --manifest data/manifests/combined.csv `
  --checkpoint artifacts/runs/baseline/best.pt `
  --benchmark artifacts/benchmark-idrid.json
```

The command writes only summary metadata to `web/public/`; detailed validation predictions and local paths remain in ignored `artifacts/`.

## Run the web interface

In another PowerShell window:

```powershell
cd web
npm install
Copy-Item .env.example .env.local
npm run dev
```

The production build is a precomputed, sample-only gallery with no upload control. To enable the local-only upload control during Vite development, set `VITE_ENABLE_LOCAL_INFERENCE=true` in `web/.env.local`; the control is disabled automatically in production builds. The case gallery remains empty until you add cases with documented display rights and attribution.

## Repository map

- `ml/retina_bench/` — manifest preparation, auditing, training, metrics, Grad-CAM, and CLI.
- `api/` — local FastAPI inference service.
- `web/` — React/Vite research workspace and sample-only case viewer.
- `configs/` — versioned experiment settings.
- `docs/` — project phases and data/model/benchmark card templates.
- `web/public/cases/` — only manually cleared public demo assets; never copy APTOS images here.

## Current state

The local workspace has APTOS and combined five-grade training scripts and manifests outside the repository. The 51.9k-row selected-source experiment is separate from the expanded all-candidate experiment documented above. No independent external benchmark has been completed. The interface shows research and benchmark states explicitly. Start with the [data manifest guide](data/manifests/README.md), [phase plan](docs/PROJECT_PLAN.md), and the runbook that matches the experiment you are running.

### Quasarix Retina

Start the local research workstation with ` .\scripts\start_quasarix.ps1 ` from the project root. Open http://127.0.0.1:8000. See [refinement verification](docs/QUASARIX_REFINEMENT_QA_20261227.md) and the [runbook](docs/QUASARIX_RUNBOOK.md). Research only.

### Quasarix V1 final release · 2026-12-29

The local workstation includes Image Studio, batch evaluation, the error
explorer, dataset inventory, model comparisons and report exports. Select a
confusion-matrix cell, filter by original grade and export the matching cases.
The D6 model is frozen and the reserved test remains locked.

From the project root, run `.\scripts\start_quasarix.ps1` and open
http://127.0.0.1:8000. To rebuild, run `npm run build` in `workstation`.
The [runbook](docs/QUASARIX_RUNBOOK.md) explains local storage and recovery.
See the [final audit](docs/QUASARIX_FINAL_SPRINT_AUDIT.md),
[QA report](docs/QA_REPORT.md), [case study](docs/PORTFOLIO_CASE_STUDY.md)
and [captioned demo](docs/videos/quasarix-final-demo.webm).

Conditional GO applies to private research demonstrations only. Clinical
use and public patient-data deployment remain NO-GO.

### Quasarix · AI That Can Be Audited

The Evidence Passport brings model identity, cohort role, denominators,
performance and false negatives together. Inspect the matching cases and
export the report from the local workstation. D6-B1 remains frozen and its
displayed development results are reused evidence. Independent clinical
performance has not been established.

See the [release verification](docs/QUASARIX_AUDITABLE_RELEASE_20261230.md)
and [runbook](docs/QUASARIX_RUNBOOK.md). Start with
` .\scripts\start_quasarix.ps1 ` and open http://127.0.0.1:8000.

### Repository checkout

Model weights, raw datasets, private run stores, APKs and audit staging copies
are excluded from this repository. To run inference, provision the authorized
D6 ONNX export at `mobile/app/src/main/assets/d6.onnx`. Its SHA-256 must be
`123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`.
See [mobile export instructions](mobile/README.md) for the pinned checkpoint
workflow. Development case exploration also requires the authorized local
manifest and prediction artifacts described in the [runbook](docs/QUASARIX_RUNBOOK.md).
The included illustration licenses are recorded in
[image permissions](docs/MOBILE_CASE_LICENSES.md).
