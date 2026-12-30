# Architecture

## Binary D5/D6 development pipeline

The current multi-source research pipeline derives binary targets from the audited D1 membership, exports train/development rows, and retains the original test separately. D5 aggregates D2 softmax probabilities. D6 trains a new EfficientNet-B0 binary head, then the final blocks. See the [binary runbook](BINARY_TRAINING_RUNBOOK.md) for exact commands and exposure limits. The older app and ResNet diagrams below describe a separate prototype and have not been migrated to the new checkpoint.

## Offline experiment

```text
APTOS / IDRiD label files
        ↓ local manifest commands
manifest audit → patient-aware APTOS train/validation split
        ↓
ResNet-18 fine-tuning → validation threshold → frozen checkpoint
        ↓
IDRiD external evaluation → metrics + prediction audit trail
```

Only `train` and `val` rows enter model fitting. `external` rows are evaluated by a separate command, and the threshold comes from validation only. The local checkpoint and per-image prediction files live under ignored `artifacts/`.

## Local research app

```text
React/Vite (127.0.0.1:5173)
        ↓ local-only request
FastAPI (127.0.0.1:8000)
        ↓ in-memory decode and input checks
PyTorch CPU/GPU inference → score + threshold + model version
        ↓ optional
Grad-CAM overlay (coarse attribution only)
```

`POST /api/research/predict` accepts one local image and an optional Grad-CAM flag. The API does not persist uploaded bytes. `GET /api/model-info`, `/api/project-status`, and `/api/benchmark` expose local project metadata. Bind the API to loopback; do not deploy this upload endpoint as the public portfolio.

## Public portfolio

The public build reads only `web/public/cases.json`, `benchmark.json`, and `project-status.json`. Case image assets are explicitly exported from an IDRiD external manifest row after a matching frozen-model evaluation. Public pages use precomputed outputs; there is no public upload control or hosted inference service.

## Quasarix local workstation · 2026-12-27

The `workstation/` React build is served by `quasarix.server` on
127.0.0.1:8000. Imports are validated, assigned generated IDs and stored as
metadata-free RGB PNG copies under the local application data directory.
The pinned ONNX CPU engine receives pixels only. Reference labels are joined
for metrics after inference. Run JSON, local pixel copies and exports remain
on the workstation. The API permits only local hosts and restricts browser
mutation origins. Historical Android and training code remain separate.
See [the runbook](QUASARIX_RUNBOOK.md) for the trust boundary and limitations.
