# RetinaBench Mobile · private research demo

The Kotlin app runs the pinned D6 ONNX model locally using ONNX Runtime CPU.
It includes four openly licensed illustrations, reference reveal, zoom,
attribution, aggregate development evidence and a synthetic RGB parity check.
The illustrations have no verified numeric source grades. The app has no
camera, arbitrary import, network permission or clinical decision features.

Read the [verification report](../docs/MOBILE_VERIFICATION_REPORT.md) and
[image permissions](../docs/MOBILE_CASE_LICENSES.md) before demonstrating it.
The D6 development results carry a cross-source overlap warning.

## Build and install

Install JDK 17+, Android SDK 36 and Gradle 8.9. The project uses Android Gradle
Plugin 8.7.3 and emits a compileSdk compatibility warning. From the repository
root in PowerShell

```powershell
$env:JAVA_HOME = 'C:\Program Files\Android\Android Studio\jbr'
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
gradle -p mobile :app:assembleDebug
$Adb = "$env:ANDROID_HOME\platform-tools\adb.exe"
& $Adb devices -l
& $Adb install -r '.\mobile\app\build\outputs\apk\debug\app-debug.apk'
& $Adb shell am start -n 'com.retinabench.demo/.MainActivity'
```

If Gradle is not on PATH, this workstation's installed distribution is
`$env:USERPROFILE\.gradle\wrapper\dists\gradle-8.9-bin\90cnw93cvbtalezasaz0blq0a\gradle-8.9\bin\gradle.bat`.
Invoke it with PowerShell's call operator. If more than one device is connected,
select the authorized device using `-s SERIAL`. See the verification report
for phone setup and release limitations.

## Reproduce model assets

The local ONNX and model metadata are private, ignored build inputs. Preserve
them and all checkpoints. The D6 export requires the pinned checkpoint and
isolated ONNX/ONNX Runtime dependencies in `mobile/.export-deps`. Use a new
assets directory if an export already exists. The GPU venv can run these
checks on CPU.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$env:PYTHONPATH = (Resolve-Path '.\mobile\.export-deps').Path
$R = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Ckpt = "$R\binary-d6-b1-e6-h1-m4-a4-p3-seed42\best_auc.pt"
# Only for a fresh assets directory with no prior D6 export
& $Py mobile/tools/export_d6.py --checkpoint $Ckpt --assets '.\mobile-new-assets'
# The open gallery requires model.json and d6.onnx in that directory
& $Py mobile/tools/prepare_open_gallery.py --checkpoint $Ckpt --assets '.\mobile-new-assets' --cache "$R\mobile-open-source"
```

The default app assets are under `mobile/app/src/main/assets`. The open gallery
script downloads only four pinned public-domain or CC BY files, verifies their
source hashes and license metadata, applies the training-cache preprocessing
and checks PyTorch/ONNX parity. Copy generated assets into a new reviewed build
only after checking the manifest. Do not overwrite prior exports.

For a numerically graded example, `mobile/tools/prepare_case.py --help` lists
the required inputs. Obtain written permission to bundle the specific image,
then use an approved train or validation row. It verifies the pinned checkpoint,
manifest and cache hash. Preserve original labels and attribution. Never use
locked-test images. The local case directory is ignored by Git.

## Verify Android

Install the debug APK first, then select an authorized device explicitly.
The output directory must not already exist.

```powershell
$Py = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path
$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $Py mobile/tools/verify_android.py --adb $Adb --serial DEVICE_SERIAL --output '.\docs\screenshots\new-qa-run'
```

The script launches the app, tests the bundled cases, zoom, evidence and RGB
parity, and saves screenshots and timing text. It does not change network
settings. Enable airplane mode manually for offline verification. The UI timing
measures ONNX execution only. Physical-device cold start, memory and thermal
tests remain separate.

## Read-only DDR/MMRDR audit

The original audit results are in [aggregate evidence](../docs/evidence/mobile-20261227).
Run with a new output path to preserve earlier work. The script opens only
the pinned train/validation manifest and its cached images.

```powershell
$R = Join-Path $env:LOCALAPPDATA 'RetinaBench'
$Out = "$R\audits\ddr-mmrdr-review-new"
& $Py scripts/audit_retina_ddr_mmrdr.py --manifests "$R\binary-v2-manifests" --cache "$R\d1-data\cache" --output $Out
& $Py scripts/summarize_retina_ddr_mmrdr.py --manifests "$R\binary-v2-manifests" --pairs "$Out\verified_pairs.csv" --predictions "$R\binary-dev-eval-20261225-223737-043\predictions.csv" --output "$Out\development_summary.json"
```

These are heuristic similarity candidates requiring human review. Keep the
fingerprint-level pair file private. No regrading or training is performed.
