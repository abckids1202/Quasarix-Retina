"""Create a blinded FDR review sample with randomly chosen controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    a = p.parse_args()
    output = a.audit / "fdr_blind_sample.csv"
    if output.exists():
        raise FileExistsError("Blind sample already exists.")
    with a.manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["source_dataset"] == "FDR26_provisional"]
    y = np.array([int(r["label"]) for r in rows])
    logits = (np.load(a.audit / "logits_a.npz")["fdr"] + np.load(a.audit / "logits_b.npz")["fdr"]) / 2
    if logits.shape != (len(rows), 5):
        raise ValueError("FDR prediction count differs.")
    exp = np.exp(logits - logits.max(1, keepdims=True))
    prob = exp / exp.sum(1, keepdims=True)
    pred, confidence = prob.argmax(1), prob.max(1)
    flagged = (pred != y) & (confidence >= .8) & ((confidence - prob[np.arange(len(y)), y]) >= .35)
    rng = np.random.default_rng(42)
    controls = []
    for grade in range(5):
        available = np.flatnonzero((y == grade) & ~flagged)
        controls.extend(rng.choice(available, size=min(20, len(available)), replace=False).tolist())
    chosen = np.concatenate([np.flatnonzero(flagged), np.asarray(controls, dtype=int)])
    rng.shuffle(chosen)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path"])
        writer.writerows([rows[i]["relative_path"]] for i in chosen)
    print(json.dumps({"flagged": int(flagged.sum()), "random_controls": len(controls),
                      "total_blinded": len(chosen)}, indent=2))


if __name__ == "__main__":
    main()
