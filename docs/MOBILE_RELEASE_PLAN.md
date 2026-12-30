# RetinaBench Mobile | private research portfolio release

## Product
A portable, offline AI research demonstration investigating whether color fundus
photographs can be classified into lower DR severity (grades 0–1) or
moderate-or-worse DR (grades 2–4). Neither class is a general eye-health decision.
The demo is not clinical screening, diagnosis, triage, or medical advice. The
app does not photograph real eyes. Future capture requires appropriate fundus
hardware, trained operators, consent and independent device-specific study.

## Baseline decision
D6 EfficientNet-B0 (384px) is provisional; D7/D8 change operating tradeoffs,
D9 probes underperformed, D10 MIL and D11 fine512 failed promotion gates.
D12 is a separate experimental pilot. Swap models only after documented
promotion on matched development evaluation and new model parity checks.

D6 threshold 0.5; 6,616 reused development images, 91.67% accuracy,
78.69% sensitivity, 95.91% specificity, 87.30% balanced accuracy, ROC-AUC
0.9563. TP 1281, TN 4784, FP 204, FN 347. Grade 2 missed 315/1103.
These are image-level development measurements, not a medical accuracy claim.
Independent test and clinical reliability remain pending. Model scores are
uncalibrated. Data permissions and patient-group independence need verification.

## Architecture
- Python: verified checkpoint -> fixed-shape ONNX (opset 17) -> SHA-pinned metadata.
- Case packaging: selected permitted train/development rows, hash check,
  exact RGB 384px Pillow resize, stripped PNG, verified PyTorch/ONNX score.
- Android: Kotlin native UI, local ONNX Runtime CPU, model/case hash and output
  parity checks, no network permission, no arbitrary upload or patient records.
- Long-term: validated input quality and uncertainty rejection, then supported
  device-specific research image acquisition. Do not enable merely by adding a camera.
- Public portfolio: existing web site may show aggregate evaluation and licensed
  static case evidence, no public upload or weight distribution absent permission.

## Implementation gates
1. **Model integration:** exporter produces reproducible D6 file, JSON contract and
   synthetic CPU parity; model hash verified. Confirm actual Android synthetic
   parity and then image-level parity on device. Never use test rows for smoke tests.
2. **Private app:** compile APK; show app evidence and honest status; after
   checking source terms, bundle 6–12 curated diverse examples (including mistakes)
   with original grade and attribution. Add per-case zoom, separate prediction and
   reference reveal, clear research result. Implement accessible layout, error/
   loading/empty states. Do not cherry-pick for metrics.
3. **Quality/uncertainty:** test invalid/non-fundus and poor-quality cases separately,
   document quality/rejection limitations. Retain withheld or uncertain outcomes;
   report coverage separately from accuracy. No live clinical input.
4. **ML freeze:** reconcile audit/unknown grouping and test exposure, choose threshold
   on separate grouped calibration, record model/config/manifest hashes; evaluate
   final frozen candidate once on suitable independent test only if it qualifies.
   If external validation is unavailable, explicitly label development-only findings.
5. **Verify release:** APK installs on owner's Android; airplane-mode smoke,
   on-device prediction and parity, latency/memory measurements, app restart,
   privacy check, permission checks, accessibility and version consistency. No
   patient identifiers or telemetry. Keep generated weights and cases private.
6. **Portfolio package:** README quick start, architecture diagram, Model/Data Cards,
   PROJECT_JOURNEY, EVALUATION_REPORT, experiment decision table, limitations,
   screenshots, APK for owner only, 90-second demo. Do not claim all-eye-health
   prediction, certainty, 95% performance, validated heatmaps, or use by clinics.

## Demo narrative (90 seconds)
0–15 s: why retinal imaging matters, cite WHO and describe the target.
15–30 s: model and why grades were grouped, explain the grade 1–2 challenge.
30–55 s: actual offline analysis of selected permission-cleared fundus photos,
including a deliberately difficult or incorrect result; show reference grade.
55–75 s: actual evaluation, confusion matrix, model-selection lesson.
75–90 s: privacy, limitations, future supervised fundus-camera integration.
No simulated patient diagnosis; label any physical capture simulation clearly.

## Current work
New mobile directory includes source, model export and curated case tooling.
Build, device runtime, image case permissions and independent evaluation must be
recorded as separate verified outcomes. See mobile/README.md for instructions.

## 2026-12-27 · Private demo review

The native gallery, D6 ONNX inference, evidence dashboard and RGB checks are
implemented. Four open illustrations are attributed in
[the permission record](MOBILE_CASE_LICENSES.md). They lack numeric reference
grades. The [verification report](MOBILE_VERIFICATION_REPORT.md) records the
emulator checks, DDR/MMRDR overlap finding and remaining physical-device gate.
The provisional private demo may be shown with its limitations. Public and
clinical release remain NO-GO. No live capture or training was added.
