# Quasarix Retina · AI That Can Be Audited

## Release decision

**GO for a local, research-only demonstration using aggregate evidence and the bundled attributed illustrations.** A private labeled demonstration is conditional on permission for the intended audience. **NO-GO for independent-performance or clinical claims.** No independent cohort has been verified or evaluated.

## What changed

The overview now foregrounds the Evidence Passport. The same component leads the development evidence and completed local evaluation pages. It identifies the model, threshold and source role, displays available denominators and metrics, emphasizes false negatives, and links to case inspection and an HTML report. Missing fields say “Not recorded” or “N/A”. Candidate external data remain unverified. Excluded from metrics includes unlabeled and unscored inputs.

The existing error explorer, threshold analysis, inference, exports and history remain in place. The local build endpoint exposes a reproducible fingerprint of the API and compiled UI. The current build ID is `ccfe4dfaefb569614d8716239bea4a01ebb09307c4b6002a2c9382ee1125360f`.

## Evidence and boundaries

The pinned D6-B1 reused-development snapshot contains 6,616 scored, labeled images. At the frozen 0.50 threshold it has 4,784 true negatives, 204 false positives, 347 false negatives and 1,281 true positives. Accuracy is 91.67%, sensitivity 78.69%, specificity 95.91% and ROC-AUC 0.9563. Grade 2 accounts for 315 of the misses. These data informed development and do not establish independent performance.

The D6 checkpoint remains in `%LOCALAPPDATA%\RetinaBench\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt`. Its SHA-256 was checked against the saved value. The ONNX SHA-256 remains `123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`. No training or locked-test evaluation was performed.

## Staged candidate

All seven files in the available privacy staging bundle matched its hash manifest. Its server and development modules differ from the current source. Replacing the current server would discard newer label-matching safeguards. The release was built from the current source and verified over localhost. No separate bundle explicitly identified as Skydive was found, so its identity could not be confirmed. Preserve the staged files for review.

## Verification

| Check | Result |
| --- | --- |
| Production UI build | Passed |
| Browser QA at 1440 × 900 and 1920 × 1080 | 19 passed at each size |
| Python sprint unit tests | 3 passed |
| Real labeled development batch | 10 previously used cases reproduced saved scores within 0.0001 |
| Four attributed illustration parity checks | Passed; median 36.03 ms, p95 43.93 ms over 20 warm local CPU runs |
| Synthetic crash and resume | Passed with 100 cases; previously saved score retained; all five export formats returned |
| Staged demo pack | 25 image hashes and label joins passed, five per grade |
| Local service | HTTP 200, matching served index, pinned model ready |

Browser tests blocked non-local requests and observed none in the tested overview workflow. The restart test used a temporary synthetic store and loopback networking. Physical disconnection from the network was not tested. The model parity timing is specific to this machine.

## Demo permissions and independent evidence

The private pack is at `%LOCALAPPDATA%\QuasarixRetina\demo-packs\algonova-v1-seed42`. It was selected before reading predictions and is deliberately grade-balanced. Its display rights remain unverified. Obtain permission for the intended audience before recording or sharing any of those images. The four bundled illustrations have individual attribution and license metadata in `mobile/app/src/main/assets/cases/index.json`. They lack verified numeric reference grades and cannot support a labeled performance claim.

The Commons file pages were checked on 2026-12-30. They list
[normal retina](https://commons.wikimedia.org/wiki/File:Fundus_photograph-normal_retina_EDA06.JPG),
[background retinopathy](https://commons.wikimedia.org/wiki/File:Fundus_retinopathy_EDA03.JPG)
and [proliferative retinopathy](https://commons.wikimedia.org/wiki/File:Fundus_Proliferative_retinopathy_EDA01.JPG)
as US public-domain works. The [Hao et al. illustration](https://commons.wikimedia.org/wiki/File:Fundus_-_diabetic_retinopathy.png)
is CC BY 4.0. Retain attribution, the license link and the description of
cropping, contrast adjustment, resizing and PNG conversion when displaying it.
These copyright statements do not establish permission for other images.

No independent source has been verified. See [data readiness](ALGONOVA_DATA_READINESS.md) for acquisition and overlap constraints. Keep the 6,615 reserved rows locked while exposure history remains unresolved.

## Screenshots

[Overview before](screenshots/quasarix-final/after-overview-1440.png) · [Overview after](screenshots/quasarix-passport/after-overview-1440.png) · [1920 px overview](screenshots/quasarix-passport/after-overview-1920.png) · [Synthetic result](screenshots/quasarix-passport/synthetic-batch-results.png)

The error-explorer screenshot hides the private image. The before image is the previous saved release screenshot.
