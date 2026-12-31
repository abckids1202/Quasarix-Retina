# V1.2 QA report · 2026-12-31

## Scope

The staged API is isolated from the live V1.1 service and its run directory.
Guard tests use synthetic CSVs and images. Synthetic ONNX inference exercises
the frozen model. Existing workstation UI tests also inspect pinned development
evidence. No training or locked-test evaluation is performed.

## Results

- Staged Python suite passed 14 tests, including direct HTTP guards, synthetic
  ONNX inference, report escaping, bounded concurrency and crash recovery.
- Python metrics matched scikit-learn on a tied-score known-answer fixture.
- Browser/Python parity passed on four synthetic fixtures, including paired
  intervals and incomplete groups.
- Browser workflow passed at 1440, 390 and 320 pixels, including downloads,
  invalid CSV, no external requests and denied private paths.
- Existing V1.1 Python regression suite passed 12 tests.
- The original public V1.1 browser regression passed at 1440, 390 and 320 pixels.
- A first SQLite test exposed an open file handle on Windows. Explicit
  connection closing fixed it. A browser request assertion initially counted
  Edge's internal file-icon UI. The revised check distinguishes HTTP traffic
  from browser-internal resources.
- Existing workstation Playwright suite passed 25/25 against the staged
  backend at 1440×900 and 25/25 at 1920×1080.
- Environment `pip check` passed. This is a dependency consistency check,
  not a vulnerability scan.
- An OSV query of eight direct packages flagged Pillow 13.0.0 with
  GHSA-rr9w-vmjp-9cg9. See [dependency audit](dependency-audit.json).
  The code does not directly use ImageMath. Private backend promotion remains
  blocked pending dependency review. Transitive packages were not audited.
- The source verifier checked 38 staged code and asset hashes. The frozen
  checkpoint and ONNX hashes matched the documented fingerprints.

## Release gates

| Phase | Decision | Reason |
| --- | --- | --- |
| Scientific audit | GO for documented audit | Source counts reconcile, overlap and exposure remain unresolved |
| Evaluation engine | GO for local research | Known-answer, scikit-learn and browser parity checks |
| Backend | NO-GO for promotion | Staged tests pass, dependency advisory requires review |
| Benchmark Lab | GO for local preview | Synthetic workflow, exports and responsive tests |
| Public package | GO for local verification | Allowlisted files and checksums; no hosted release |
| Independent evaluation | NO-GO | Cohort and protocol need approval |

Browser tests exercise the local preview, not a hosted deployment or
operating-system network outage. The public ZIP is verified separately against
its manifest. A physical-device accessibility review remains open.
The staged private service has no production or clinical release approval.

## Toolkit refinement · 2026-12-31

The staged suite passed 15 tests. Browser and Python outputs matched on
synthetic fixtures including repeated declared hashes, conflicting grades,
split crossings and missing groups. Known-answer metrics were compared with
scikit-learn. The browser workflow passed at 1440, 390 and 320 pixels, including
the synthetic integrity example, role metadata, downloads and invalid input.
No image hashes were computed by the browser. No external or locked-test
inference was run. The private backend remains unpromoted.
