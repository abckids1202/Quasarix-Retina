"""Exploratory grade-matched image-domain classification. Never opens test images."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import pyarrow.parquet as pq


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def features(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    mask = rgb.max(2) > 0.04
    if mask.sum() < 100:
        mask = np.ones((64, 64), dtype=bool)
    result = [float(mask.mean())]
    for channel in range(3):
        c = rgb[:, :, channel]
        vals = c[mask]
        result.extend([float(vals.mean()), float(vals.std())])
        result.extend(np.histogram(vals, bins=16, range=(0, 1), density=False)[0] / len(vals))
        result.extend([float(np.abs(np.diff(c, axis=0)).mean()), float(np.abs(np.diff(c, axis=1)).mean())])
        result.extend(float(c[y:y+16, x:x+16].mean()) for y in range(0, 64, 16) for x in range(0, 64, 16))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--d4", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new output path.")
    val = [r for r in rows(a.d1 / "data/phase6_manifest.csv") if r["split"] == "val"]
    fdr = [r for r in rows(a.d4 / "data/phase6_manifest.csv") if r["source_dataset"] == "FDR26_provisional"]
    if len(val) != 6616 or len(fdr) != 1740:
        raise ValueError("Unexpected input counts.")
    groups = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                           columns=["image_id", "split_group_id"]).to_pylist()
    group_map = {r["image_id"]: r["split_group_id"] for r in groups}
    rng = np.random.default_rng(42)
    samples, domains, grades, group_ids = [], [], [], []
    for domain, collection, cache in ((0, val, a.d1 / "cache"), (1, fdr, a.d4 / "cache")):
        for grade in range(5):
            candidates = [r for r in collection if int(r["label"]) == grade]
            for i in rng.choice(len(candidates), size=min(100, len(candidates)), replace=False):
                row = candidates[i]
                samples.append(features(cache / row["relative_path"]))
                domains.append(domain)
                grades.append(grade)
                stem = Path(row["relative_path"]).stem
                group_ids.append("d1:" + group_map[stem] if domain == 0 else "fdr:" + stem)
    x, y, grade, group = map(np.asarray, (samples, domains, grades, group_ids))
    strat = 5 * y + grade
    probs = np.zeros(len(y))
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    with threadpool_limits(limits=1):
        for train, check in splitter.split(x, strat, group):
            if set(group[train]) & set(group[check]):
                raise ValueError("Group leakage in domain classifier.")
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, random_state=42))
            model.fit(x[train], y[train])
            probs[check] = model.predict_proba(x[check])[:, 1]
    result = {"rows": len(y), "domain_counts": {"d1_validation": int((y == 0).sum()), "fdr": int((y == 1).sum())},
              "cross_validated_domain_auc": float(roc_auc_score(y, probs)),
              "cross_validated_balanced_accuracy": float(balanced_accuracy_score(y, probs >= .5)),
              "domain_auc_by_grade": {str(g): float(roc_auc_score(y[grade == g], probs[grade == g])) for g in range(5)},
              "limitations": "Exploratory grade-matched sample. FDR patient IDs unavailable; groups are image hashes. "
                             "Domain separability does not establish label errors or clinical performance. No test images used."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
