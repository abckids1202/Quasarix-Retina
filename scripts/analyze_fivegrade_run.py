"""Summarize saved five-grade predictions without loading the model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


GRADES = [0, 1, 2, 3, 4]


def summarize_group(frame: pd.DataFrame) -> dict:
    truth = frame["grade"].astype(int)
    predicted = frame["predicted_grade"].astype(int)
    error = (truth - predicted).abs()
    qwk = float(cohen_kappa_score(truth, predicted, labels=GRADES, weights="quadratic"))
    return {
        "n": len(frame),
        "accuracy": float(accuracy_score(truth, predicted)),
        "quadratic_weighted_kappa": qwk if math.isfinite(qwk) else None,
        "macro_f1": float(f1_score(truth, predicted, labels=GRADES, average="macro", zero_division=0)),
        "mean_absolute_grade_error": float(error.mean()),
        "errors_at_least_two_grades": int((error >= 2).sum()),
        "majority_class_accuracy": float(truth.value_counts().max() / len(truth)),
        "grade_counts": {str(k): int(v) for k, v in truth.value_counts().sort_index().items()},
        "confusion_matrix": confusion_matrix(truth, predicted, labels=GRADES).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Review directory, defaults to RUN_DIR/evaluation_review")
    args = parser.parse_args()
    output = args.output or args.run_dir / "evaluation_review"
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    source_rows = []
    grade_rows = []
    for split in ("validation", "test"):
        frame = pd.read_csv(args.run_dir / f"{split}_predictions.csv")
        required = {"source", "grade", "predicted_grade"}
        if frame.empty or not required.issubset(frame.columns):
            raise ValueError(f"{split} predictions must contain rows and columns {sorted(required)}")
        summary[split] = {"overall": summarize_group(frame), "by_source": {}}
        for source, part in frame.groupby("source", sort=True):
            metrics = summarize_group(part)
            summary[split]["by_source"][str(source)] = metrics
            source_rows.append({"split": split, "source": source, **{
                key: value for key, value in metrics.items() if key not in {"grade_counts", "confusion_matrix"}
            }})
        precision, recall, f1, support = precision_recall_fscore_support(
            frame["grade"], frame["predicted_grade"], labels=GRADES, zero_division=0
        )
        for grade in GRADES:
            grade_rows.append({"split": split, "grade": grade, "support": int(support[grade]),
                               "precision": float(precision[grade]), "recall": float(recall[grade]),
                               "f1": float(f1[grade])})
    pd.DataFrame(source_rows).to_csv(output / "source_metrics.csv", index=False)
    pd.DataFrame(grade_rows).to_csv(output / "grade_metrics.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved evaluation summaries to {output.resolve()}")


if __name__ == "__main__":
    main()
