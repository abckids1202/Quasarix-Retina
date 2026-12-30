# Quasarix Retina V1 · QA report

## Decision

**Conditional GO** for a private, local research portfolio demo. **NO-GO** for clinical screening, diagnosis, public deployment with patient data or claims of independent performance.

## Verified checks · 2026-12-28

| Check | Result |
| --- | --- |
| Production UI build | Passed |
| Python unit tests | 5 passed |
| Playwright browser suite | 9 passed at each of 1440 × 900 and 1920 × 1080 |
| Desktop layouts | 1440 × 900 and 1920 × 1080 |
| Compact layout | 390 × 844 navigation and overflow check passed |
| Page identity and console | Title matched and no application console errors in the overview/evidence flow |
| Confusion-cell navigation | All four cells matched their saved counts |
| Filters | Grade, source, score range and outcome supported |
| Real labeled batch | 10 reused development images, two per grade, two sources |
| Batch score parity | Maximum difference 0.0 against saved predictions |
| Frozen checkpoint and ONNX | SHA-256 verified |
| Aggregate metric recomputation | All confusion, grade, source, ROC, PR, histogram and reliability values matched |
| Illustration preprocessing | Four tensor hashes and PyTorch/ONNX scores passed |
| Exports | CSV, JSON, manifest, metrics and printable HTML checked |
| Privacy and input checks | Locked role, invalid grade, cross-site request and unconfirmed deletion rejected |
| Batch safeguards | Duplicate and unmatched labels reported, cancellation retained partial results |
| Export safety | Dataset metadata present and spreadsheet formula strings escaped |
| Browser network | No external requests in the blocked-network browser test |

The real batch produced 3 true negatives, 1 false positive, 1 false negative and 5 true positives. It is a pipeline check, not a performance estimate. No private images are included in this report.

## Evidence

- [Real batch QA](evidence/quasarix-real-batch-qa-20261228.json)
- [Metric and checkpoint QA](evidence/quasarix-metric-qa-20261228.json)
- [Preprocessing parity](evidence/quasarix-parity-current.json)
- [Earlier CPU/GPU timing audit](evidence/quasarix-refinement-audit-20261227-v2.json)
- [Before](screenshots/quasarix-v1/before-overview.png) and [after](screenshots/quasarix-v1/after-overview-1440.png)
- [1920 px dashboard](screenshots/quasarix-v1/after-overview-1920.png)
- [Evidence charts](screenshots/quasarix-v1/development-evidence.png) and [synthetic batch](screenshots/quasarix-v1/synthetic-batch-results.png)
- [Captioned demo recording](videos/quasarix-v1-demo.webm) · 1280 × 800, no audio

## Defects found and fixed

The batch completion status could become visible before metrics were saved. Completion now publishes after final metrics are persisted. The printable export also encountered a Python name collision in its AUC formatting. The export test now covers every format. Earlier browser runs exposed both issues.

## Reproduce

From the project root, with the existing Python environment and Node dependencies installed:

```powershell
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix_evidence
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix_real_batch
& .\.venv-gpu\Scripts\python.exe -m scripts.verify_quasarix
.\scripts\test_quasarix.ps1
.\scripts\test_quasarix_desktops.ps1
```

The real-batch verifier creates an isolated temporary local run and removes its temporary image copies when it exits. It uses only the pinned development split. The full test script builds the UI and runs browser tests on port 8123. Stop any other service using that port first.

The desktop script runs the complete browser suite at both resolutions. The Browser plugin was unavailable, so QA used the installed Playwright and Edge browser. The research snapshot can be rebuilt with `python -m scripts.build_quasarix_research_evidence --output <new-file>`. It refuses to overwrite an existing file. A rebuild matched the pinned snapshot byte for byte.

## Remaining limitations

The desktop browser tests use local request blocking. A full operating-system network-disconnected test remains outstanding. Source overlap, patient independence, labels and clinical image gradability require independent review. Candidate external uploads remain unverified. The application does not establish licensing or patient independence. Local files and reports need appropriate access controls and deletion practices.

The locked test was not opened or evaluated. No training was started and no checkpoints were modified.

## Final V1 sprint · 2026-12-29

| Check | Result |
| --- | --- |
| Production build | Passed |
| Python tests | 8 passed, including interrupted-run recovery and threshold ties |
| Playwright | 13 passed at 1440 × 900 and 13 at 1920 × 1080 |
| Real labeled browser batch | 10 reused-development images, two per grade; scores within 0.0001 of saved predictions |
| Independent API parity check | Maximum saved-score difference 0.0 across the same 10-image selection |
| Filtered export | 315 unique grade 2 false-negative IDs; no paths |
| Metrics | Recomputed confusion, grade/source counts, ROC, PR, histogram and reliability |
| Registry | Rebuilt 7 comparison entries and 4 D6 epochs byte-identical to pinned snapshot |
| Model parity | Four open illustrations; maximum PyTorch/ONNX score difference 0.00002301 |
| CPU timing | 20 warm runs, median 40.53 ms, p95 44.95 ms; cold load 116.96 ms |
| Recovery | Interrupted startup state tested without inference; cancelled run resumed without rescoring completed cases |
| File safety | Invalid grades, locked role, cross-site requests, duplicates, unmatched labels and unconfirmed deletion tested |
| Privacy | Local browser requests only in blocked-network test; screenshots and video omit private development images |

The first browser pass exposed a navigation rendering error. The group-label
name collision was fixed before the passing runs. A verification assertion
initially used the older 52,927-row training count. The pinned binary-v2
manifest includes 3,749 additional train-only rows, for 56,676 total.

Evidence is in [sprint QA](evidence/quasarix-sprint-qa-20261229.json),
[parity](evidence/quasarix-parity-final-20261229.json) and the
[feature audit](QUASARIX_FINAL_SPRINT_AUDIT.md).
[Before](screenshots/quasarix-v1/after-overview-1440.png) and
[after](screenshots/quasarix-final/after-overview-1440.png) show the V1
baseline and final overview. [Error explorer](screenshots/quasarix-final/error-explorer.png)
redacts the private image. [Final walkthrough](videos/quasarix-final-demo.webm)
uses a permission-cleared illustration and synthetic batch labels.

**Conditional GO** for a private local research demonstration. **NO-GO** for
clinical use, independent-performance claims or public patient-data hosting.
Operating-system network disconnection, independent validation and clinical
label/gradability review remain outstanding. No training or locked-test
evaluation occurred.

## Evidence Passport verification · 2026-12-30

Production build passed. Browser QA passed 19 tests at 1440 × 900 and 19 at
1920 × 1080. Three Python unit tests passed. A real 10-case reused-development
batch matched saved scores within 0.0001. The synthetic 100-case process restart
test recovered a saved score and completed all five export formats.

Four illustration parity checks passed. The local CPU median was 36.03 ms
and p95 was 43.93 ms across 20 warm runs. Physical network disconnection remains
untested. The private demo pack passed hash and label checks, with display
permission still unverified.

See the [release report](QUASARIX_AUDITABLE_RELEASE_20261230.md). Local
research demonstration is approved within the stated permission limits.
Independent-performance and clinical claims remain NO-GO.
