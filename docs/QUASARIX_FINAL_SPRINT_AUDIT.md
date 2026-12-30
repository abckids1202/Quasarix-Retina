# Quasarix V1 final refinement audit · 2026-12-29

## Scope and evidence

Private localhost research workstation. The frozen D6-B1 model is the only
inference model. No training, relabeling, locked-test inference or model
replacement took place. The service reads the checksum-pinned train/validation
manifest and development predictions. The reserved count comes from the
checksum-pinned manifest record alone.

The [sprint verification](evidence/quasarix-sprint-qa-20261229.json) records
56,676 training metadata rows, 6,616 reused development rows, 10 source
names and 6,615 reserved rows in aggregate. Source names include aliases and
cropped copies. They do not represent ten independent cohorts. See the
[data audit](DATA_AUDIT_REPORT.md) for inherited mappings and overlap risks.

## Feature audit

| Area | Before | Final V1 state |
| --- | --- | --- |
| Overview and navigation | Working data-first dashboard | Retained; added collapsible sidebar and workflow destinations |
| Image Studio | Working ONNX inference, preview and zoom | Named studio, responsive split view, preview error state |
| Batch | Working preflight, inference, cancellation | Added workflow stages and explicit resume of stopped runs |
| Error explorer | Working cell drilldown and filters | Added count/percentage matrix, filtered CSV export and case identifiers |
| Dataset explorer | Missing as a dedicated view | Added pinned train/development source and grade aggregates; no test browsing |
| Research charts | Working ROC, PR, calibration, grades, history | Added score histograms by reference class and descriptive threshold sweep |
| Model lab | Working saved comparison and history | Added artifact/config identifiers and separated historical narrative |
| Reports and history | Working run exports and deletion | Added report library, pinned development exports and searchable history |
| Recovery | Incomplete after process interruption | Startup marks running jobs interrupted; explicit resume skips saved scores |
| Independent clinical performance | Unsupported | Unchanged; no clinical claim is displayed |
| Full OS-disconnected test | Unverified | Browser network requests blocked during QA; OS isolation remains untested |

## Evidence and safety

The D6 ONNX SHA-256 is
`123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`.
The checkpoint SHA-256 is
`996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`.
The train/validation manifest SHA-256 is
`e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`.
The [development snapshot](evidence/quasarix-development-20261227.json)
and [comparison snapshot](evidence/quasarix-research-20261228.json) are pinned
by the API. Comparison budgets differ. Threshold exploration is descriptive
and leaves the frozen threshold at 0.50.

The matrix is TN 4,784, FP 204, FN 347 and TP 1,281. Grade 2 contributes
315 false negatives. Filtered export contains 315 unique case IDs for that
selection. No private image is included in screenshots or the recording.
The [parity check](evidence/quasarix-parity-final-20261229.json) uses four
permission-cleared illustrations. The browser QA includes a real 10-image
reused-development batch, plus a synthetic batch for export and safety tests.

## Review limits

Known DDR/MMRDR overlap, inherited label mappings and incomplete patient IDs
remain unresolved. The 264 heuristic MMRDR development matches to DDR training
candidates include 25 binary disagreements. No automatic regrading occurred.
The app cannot establish clinical gradability or independent patient provenance.
Use only permission-cleared, de-identified non-test inputs. Local outputs contain
sensitive image copies and should live in an access-controlled directory.

## Release decision

**Conditional GO** for a private, local research portfolio demonstration.
**NO-GO** for clinical use, real-person screening, public patient-data hosting
or independent-performance claims. Independent patient/source-separated
validation, qualified label and gradability review, and an OS-disconnected
deployment check remain outstanding.

## Changed files

- API and evidence logic · `quasarix/server.py`, `quasarix/development.py`
- Interface · `workstation/main.jsx`, `ui.jsx`, `Explorer.jsx`,
  `Batch.jsx`, `Research.jsx`, `EvidencePanels.jsx`, `final-sprint.css`
- Verification · `tests/test_quasarix_sprint.py`,
  `workstation/qa/workstation.spec.js`, `scripts/test_quasarix.ps1`,
  `scripts/verify_quasarix_sprint.py`
- Recording · `scripts/record_quasarix_final_demo.mjs`,
  `docs/videos/quasarix-final-demo.webm`, `docs/screenshots/quasarix-final/`
- Documentation · `README.md`, `docs/PROJECT_JOURNEY.md`,
  `docs/EVALUATION_REPORT.md`, `docs/MODEL_CARD.md`, `docs/QA_REPORT.md`,
  `docs/PORTFOLIO_CASE_STUDY.md`, `docs/QUASARIX_RUNBOOK.md` and this audit
- New aggregate evidence · `docs/evidence/quasarix-sprint-qa-20261229.json`,
  `docs/evidence/quasarix-parity-final-20261229.json`
