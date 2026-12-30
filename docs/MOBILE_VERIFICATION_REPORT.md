# RetinaBench mobile verification · 2026-12-27

## Decision

**Conditional GO for a private, supervised software demonstration on the tested
emulator. NO-GO for clinical use, public distribution, independent accuracy
claims, or model promotion.** Physical-device acceptance remains open. The
debug APK contains private research weights whose redistribution rights have not
been established. Keep it and the screenshots private.

## Delivered

- Native Kotlin gallery, image preview, pinch/double-tap/drag zoom, local ONNX
  inference, score and threshold-proximity warning, reference reveal and
  attribution. Four open illustrations are bundled. Their source captions do
  not supply numeric grades, which the app explicitly marks unavailable.
- Evidence dashboard reads aggregate D6 metrics from a pinned development
  report and displays the confusion matrix and overlap warning.
- The APK has no camera, Internet or arbitrary-image import feature. The
  model and case hashes are checked, and a case prediction is withheld if its
  Android score differs from the recorded PyTorch score by more than 0.0001.
  Android also checks the exact SHA-256 of the little-endian CHW float32 input
  against Python for each prepared image and each synthetic RGB vector.
- The source images and license details are in [the permissions record](MOBILE_CASE_LICENSES.md).
  Model scores are uncalibrated and do not establish a healthy eye or diabetes.

## Model evidence

D6 at threshold 0.50 on 6,616 reused development images reported 91.67%
accuracy, 78.69% sensitivity and 95.91% specificity. TN 4,784, FP 204,
FN 347, TP 1,281. Grade 2 recall was 788/1,103 and grade 1 false positives
were 126/565. These are the saved development results, with a material
overlap caveat described below. No locked-test predictions were opened.

The [D12 versus D6 comparison](evidence/mobile-20261227/d12-vs-D6.json)
was NO-GO. On its 3,274-row check, D12 made 283 errors versus 275 for D6,
with matched-specificity grade 2 recall delta −0.33 percentage points
and paired 95% interval −2.77 to +1.13 pp. AUC delta was −0.00023.
Keep the D6 export as a provisional demonstration baseline. E1 and E2
also failed their scaling gates as recorded in the project journey.

## DDR/MMRDR audit

The read-only audit used the exact pinned binary-v2 train/validation manifest
with SHA-256 `e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2`.
It checked 3,383 DDR training and 9,911 MMRDR train/development cached images
against their recorded SHA-256. A 64-bit pHash radius of 2 over eight
orientations generated candidates, followed by cropped grayscale SSIM ≥0.97
and normalized RMSE ≤0.06. See [aggregate audit](evidence/mobile-20261227/ddr-mmrdr-summary.json)
and [development breakdown](evidence/mobile-20261227/ddr-mmrdr-development.json).

Of 2,535 candidate pairs, 2,267 passed pixel verification. None had identical
cache SHA-256. There were 333 grade disagreements and 207 binary disagreements
across all verified pairs. The 264 cross-split pairs linked 264 distinct MMRDR
development rows to DDR training candidates. Those pairs included 38 grade
and 25 binary disagreements. These are heuristic matches, not adjudicated
identical images or proven annotation errors. Differently cropped or registered
copies may be missed, and visually similar images may be falsely linked.

Among linked MMRDR development rows, D6 made 11/26 grade 1 and 14/62 grade 2
errors. Among unlinked rows it made 48/108 and 35/137 respectively. DDR has
no development rows here, and patient identities are incomplete. The pair
details remain in the local audit directory because fingerprints can be
linked back to the manifest. No labels were changed. Prioritize blinded
source-level review and an independent patient/source-separated evaluation
before making generalization claims.

## Acceptance boundaries

Emulator checks and screenshots are recorded in
[the final QA folder](screenshots/mobile-20261227-final/verification.json).
The [gallery](screenshots/mobile-20261227-final/01-gallery.png),
[inference](screenshots/mobile-20261227-final/02-inference.png),
[zoom](screenshots/mobile-20261227-final/03-zoom.png),
[evidence](screenshots/mobile-20261227-final/04-evidence.png) and
[parity](screenshots/mobile-20261227-final/05-parity.png) screenshots are
actual emulator captures. Network Wi-Fi and mobile data were disabled on that
emulator during testing. Timings cover ONNX execution and exclude decoding,
preprocessing and session creation. Emulator timings do not establish phone
latency.

On the Android 16 x86-64 emulator, all four illustration inputs passed the
Python/Android tensor fingerprint and score checks. All three synthetic RGB
vectors passed with maximum score difference 0.000005. Invalid dimensions
were rejected. The three-vector mean ONNX run was 220.4 ms. Single illustration
runs ranged from 409.8 to 885.6 ms under emulator load. These are smoke timings,
not a controlled latency benchmark. Gallery navigation, reference reveal,
zoom controls and the evidence screen were exercised.

No physical Android device was attached. Provide an authorized Android 8+
device with USB debugging and an approved connection to measure cold/warm
latency, memory, thermal behavior and offline restart on the target hardware.
For numerically graded gallery cases, provide written APK redistribution
permission and original grade/attribution for approved train/development rows.
No live capture, real-person diagnosis or further training was enabled.

## Installation

On Windows, with Android platform-tools installed and the phone owner’s
authorization, enable Developer options and USB debugging, connect by USB,
and accept the device’s debugging prompt. Then run

```powershell
Set-Location 'C:\Users\charl\OneDrive\Documents\ChatGPT\Diabetes'
$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $Adb devices -l
& $Adb install -r '.\mobile\app\build\outputs\apk\debug\app-debug.apk'
& $Adb shell am start -n 'com.retinabench.demo/.MainActivity'
```

If multiple devices appear, add `-s DEVICE_SERIAL` before each ADB command.
If installation reports a signature mismatch, preserve any existing app data
before choosing whether to uninstall the old debug build. For an offline
check, enable airplane mode on the phone, reopen the app, run each gallery case
and the Checks tab, and inspect Evidence. Record the device model, Android
version and displayed ONNX timings. Repeat after a cold start. Do not submit
personal images.

## Reproduction

The [build verification record](evidence/mobile-20261227/build-verification.json)
binds the debug APK SHA-256 to the permission dump and lint result. The APK
is version 0.2-research. Android lint reported zero errors and two warnings
about target SDK age and custom-view click accessibility. The zoom view
implements a click handler and provides separate zoom buttons. Accessibility
service testing on a physical device remains pending.

Build with JDK 17+, Android SDK 36 and Gradle 8.9. From the project root run
`gradle -p mobile :app:assembleDebug`. The installed Android Studio JBR and
Gradle distribution can also be used as shown in [mobile/README.md](../mobile/README.md).
The build used cached dependencies with `--offline`. The Android Gradle plugin
warned that compileSdk 36 exceeds its tested maximum of 35 and that several
system-bar APIs are deprecated. Build and emulator checks succeeded.

The audit commands and output locations are documented in the
[mobile runbook](../mobile/README.md). All prior checkpoints were preserved.
