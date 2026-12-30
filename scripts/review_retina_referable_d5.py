"""Secondary grade >=2 research endpoint on the D5 calibration/check partition."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from audit_retina_d5 import grouped_partition, ROOT, pq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new output path.")
    with (a.d1 / "data/phase6_manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    if len(rows) != 6616:
        raise ValueError("Unexpected validation size.")
    from train_retina_d1 import sha
    signature = json.loads((a.audit / "signature.json").read_text(encoding="utf-8"))
    if sha(a.d1 / "data/phase6_manifest.csv") != signature["d1_manifest_sha256"]:
        raise ValueError("D1 manifest changed.")
    groups = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                           columns=["image_id", "split_group_id"]).to_pylist()
    lookup = {r["image_id"]: r["split_group_id"] for r in groups}
    group_ids = np.array([lookup[Path(r["relative_path"]).stem] for r in rows])
    grade = np.array([int(r["label"]) for r in rows])
    tune, check = grouped_partition(grade, group_ids)
    logits = np.load(a.audit / "logits_b.npz")["val"]
    if logits.shape != (len(rows), 5):
        raise ValueError("Unexpected logits.")
    exp = np.exp(logits - logits.max(1, keepdims=True))
    prob = (exp / exp.sum(1, keepdims=True))[:, 2:].sum(1)
    truth = grade >= 2
    positives = np.sort(prob[tune][truth[tune]])[::-1]
    threshold = float(positives[int(np.ceil(.90 * len(positives))) - 1])
    y, s = truth[check], prob[check]
    pred = s >= threshold
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    result = {"endpoint": "source DR grade >=2; DME is not represented", "threshold_selected_on": "tune only",
              "target_tune_sensitivity": .90, "threshold": threshold, "check_rows": len(check),
              "accuracy": (tp + tn) / len(y), "sensitivity": tp / (tp + fn),
              "specificity": tn / (tn + fp), "precision": tp / (tp + fp) if tp + fp else None,
              "negative_predictive_value": tn / (tn + fn) if tn + fn else None,
              "auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
              "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
              "limitations": "Secondary exploratory endpoint. Checkpoint was selected using full validation. "
                             "Not a clinical screening validation. No test inference.",
              "test_evaluated": False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
