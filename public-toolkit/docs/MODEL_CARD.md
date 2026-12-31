# Model card · D6-B1

Research demonstration only. No diagnostic, screening, triage or treatment use.
The frozen EfficientNet-B0 binary model groups reference grades 0–1 and 2–4.
The selected threshold is 0.50. The output is an uncalibrated score.

- ONNX SHA-256 `123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7`
- Checkpoint SHA-256 `996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431`
- Input is RGB resized to 384×384 with Pillow bilinear interpolation, scaled
  by 1/127.5 then shifted by −1, and arranged as float32 NCHW.
- Reused development, 6,616 images, threshold 0.50 — accuracy 91.67%,
  sensitivity 78.69%, specificity 95.91%, ROC-AUC 0.9563.
- Confusion matrix, reference rows 0–1 then 2–4 — `[[4784,204],[347,1281]]`.

The historical 264 cross-source candidates can compromise independence.
Unknown patient links and label differences remain. Independent performance
is unknown. No locked-test outcomes were accessed in this stage. The toolkit
does not load weights or infer from images in the public browser.
