# V1.2 stage journey

## 2026-12-31

Preserved V1.1 and D6-B1 at threshold 0.50. The V1.1 RC ZIP SHA-256 is
`9b2dee03ebd838646701a50ebca5da4127862dd438fe10003b198977a81c3eb1`.
The recording guide is in the original repository. No submission receipt
was available, so completion remains unverified.

Audited the pinned train/development manifest and saved aggregate reports.
The first audit draft incorrectly checked patient-field names absent from the
manifest. The corrected audit records group IDs as group IDs. The final
aggregate reconciles source/grade counts against the development report.
The 264 cross-source candidate rows and 25 binary disagreement pairs remain
unresolved. No labels were changed.

Built a separate local evaluation library, browser lab and private backend
stage. A Windows SQLite file-handle cleanup failure was fixed by explicitly
closing connections. Synthetic tests and browser checks passed. No new
external inference, locked-test access, training, push or deployment occurred.

The second release candidate expands group bootstrap intervals to sensitivity,
specificity and balanced accuracy, including paired differences. The earlier
candidate and source fingerprint were retained. A direct-package OSV query
flagged a Pillow advisory. Private backend promotion is blocked pending review.

Added a local-only declared-hash integrity audit, source-by-grade errors,
calibration plots and subgroup intervals. Synthetic browser and Python
comparisons passed. Repeated hashes are review signals, and no image identity
or independence was established. Historical artifacts and D6 remain unchanged.
