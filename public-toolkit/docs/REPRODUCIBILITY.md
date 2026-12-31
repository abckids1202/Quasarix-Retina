# Reproducibility

Run the CLI on the bundled synthetic CSV with a new output path. Input SHA-256
is computed over the exact file bytes. The report records the toolkit version,
declared model, optional model hash, threshold and seed. The deterministic
32-bit linear congruential generator resamples declared groups for 500 draws by
default. The CLI accepts up to 5,000 draws. Intervals cover accuracy,
sensitivity, specificity and balanced accuracy, including paired differences
when two models are supplied. Each interval records its valid draw count.

ROC-AUC is the tied-score rank statistic. Average precision is the
non-interpolated precision-recall summary. Brier score is mean squared error
against binary labels. Scores need not be calibrated probabilities.
Threshold comparisons use score ≥ threshold. Missing scores or labels are
excluded from metrics with explicit counts. Single-class AUC and undefined
rates are null.

The browser and Python implementations are checked on identical synthetic
fixtures, including ties, missing values, grouping and paired scores.
The public browser runs a local worker and keeps raw records in memory only.
Exports contain aggregate source labels, so use non-identifying source names.
No result establishes provenance or independent performance.

For the private audit, run `audit.py --output NEW_PATH` in the original repository environment.
It requires the pinned train/development manifest and saved evidence files.
It writes a new aggregate file and refuses to overwrite it. Do not distribute
the original manifest or predictions. The private audit script is excluded
from the standalone public package.
