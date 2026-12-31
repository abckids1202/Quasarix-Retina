# Quasarix Retina · Benchmark Lab V1.2

This standalone research toolkit evaluates non-identifying binary score CSVs
locally. The included Evidence Studio illustrates historical reused-development
evidence. The Benchmark Lab results are user supplied and unverified.
No image upload, model weights, inference API or patient data are included.

## Run

Use Python 3.10 or later. From the extracted directory run

```powershell
python .\serve.py
```

Open http://127.0.0.1:8081 and select Benchmark Lab. Download the synthetic
example, select it and evaluate. The browser computes locally. Use Ctrl+C
to stop the server. A secure context such as loopback is required for SHA-256.

## CLI

```powershell
python -m quasarix_eval .\site\synthetic-example.csv --output .\example-report.json --sweep
```

Output files must be new. CSV columns are `id,grade,score` with optional
`score2,group,split,source,sha256,pixel_sha256`. Use synthetic or non-identifying IDs and source
names. Grades are 0–4 or blank and scores are 0–1 or blank. Limit 2 MiB and
10,000 rows. Two scores must be aligned for every labeled row when comparing.
Use `python -m quasarix_eval --help` for options.

The lab shows ROC/PR, reliability, Brier score, 10-bin calibration error and
source-by-grade errors. Declared group IDs enable bootstrap intervals; subgroup
intervals use up to 200 draws and require at least two complete groups. Declared
SHA-256 columns can flag repeated hashes and split or label disagreements.
The lab does not read images or verify hashes, patient identity, or independence.
Try `site/synthetic-integrity.csv` for a deliberately conflicting synthetic example.

## Verify

```powershell
python .\verify_package.py
python -m unittest discover -s .\tests -v
```

The tests require Node.js and scikit-learn. The library and preview server
have no third-party Python dependencies. The checksum manifest verifies
package integrity, not the accuracy of user-supplied labels.

## Limits

The fixed D6-B1 threshold is 0.50. The historical 91.67% accuracy is from
reused development data. No independent or clinical performance is established.
Do not use the toolkit for patient decisions. Read the dataset card, model
card, protocol and scientific audit in `docs/`.
