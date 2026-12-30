# Quasarix refinement verification · 2026-12-27

## Decision
Conditional GO for a private, local research demonstration. NO-GO for clinical use, independent performance claims or public deployment. No training, checkpoint changes or locked-test evaluation were performed.

## Evidence
The frozen D6-B1 model was checked against its pinned PyTorch checkpoint on four permission-cleared illustrations. The maximum ONNX/PyTorch score difference was 0.00002289; PyTorch batch/single difference was 0.00000012. Repeated ONNX inference was identical. See [measured audit](evidence/quasarix-refinement-audit-20261227-v2.json).

ONNX CPU processed four images in a median 138.67 ms including preprocessing, approximately 28.85 images/s. GTX 1650 PyTorch batch-four median was 24.03 ms excluding input transfer, with 160.91 MiB peak allocated. The serving application uses ONNX CPU. Process peak working set for the combined audit was 1205.63 MiB. These short measurements are hardware-specific.

## Scope
The saved reused-development evaluation covers 6,616 images. Accuracy 91.67%, sensitivity 78.69%, specificity 95.91%, AUC 0.9563. It includes 347 false negatives and 204 false positives. Grade 2 accounts for 315 misses and grade 1 for 126 false positives. These are historical results, not an independent test. The explorer reads the pinned development predictions and manifests; image hashes are checked before serving.

The redesigned interface provides local single-image and batch workflows, preflight, persistent runs, export, interactive error inspection, evidence and model history. Raw scores are uncalibrated. Image quality checks are technical only. Grad-CAM was not implemented.

## Limitations
Known DDR/MMRDR heuristic matches and label disagreements remain unresolved. Patient independence and external validation remain unverified. No labels were changed. Browser request blocking is not a substitute for a full OS network-disconnected test. Clinical validation, prospective study, regulatory review and security review are required before any clinical deployment.
