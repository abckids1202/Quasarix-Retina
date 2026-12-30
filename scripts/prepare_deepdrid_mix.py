"""Prepare a separate DeepDRiD regular-view training addition for D.

Uses eye-level labels, excludes low-quality/ungradable views, and conservatively
excludes a whole DeepDRiD patient if a candidate overlaps the old raw hash index.
The original validation/test split is unchanged. Hash screening is heuristic.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from prepare_retina_phase2 import hash_gray
from prepare_retina_phase3 import standardize


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep", type=Path, required=True, help="DeepDRiD-1.1 inner root")
    p.add_argument("--base", type=Path, required=True, help="Existing ssl-prepared-4")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Output exists. Choose a new directory.")
    original = a.base / "data/phase6_manifest.csv"
    with original.open(encoding="utf-8", newline="") as f:
        old = list(csv.DictReader(f))
    if Counter(r["split"] for r in old) != {"train": 52927, "val": 6616, "test": 6615}:
        raise ValueError("Unexpected original split.")
    root = a.deep / "regular_fundus_images/regular-fundus-training"
    with (root / "regular-fundus-training.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    files = {}
    for path in (root / "Images").rglob("*.jpg"):
        if path.name in files:
            raise ValueError("Duplicate image basename.")
        files[path.name] = path
    hashes = pq.read_table(ROOT / "artifacts/audits/retina-phase2-20261216-validated/image_hashes.parquet",
                           columns=["phash_variants", "sha256"]).to_pylist()
    reference = np.array([r["phash_variants"][0] for r in hashes], dtype=np.uint64)
    exact = {r["sha256"] for r in hashes}
    candidates, blocked, excluded = [], set(), Counter()
    for row in rows:
        patient = row["patient_id"]
        name = re.split(r"[/\\]", row["image_path"])[-1]
        match = re.fullmatch(r"(.+)_([lr])\d+\.jpg", name, re.I)
        if not patient or not match or match.group(1) != patient or name not in files:
            raise ValueError("Unresolved patient, laterality or image path.")
        grade = row["left_eye_DR_Level" if match.group(2).lower() == "l" else "right_eye_DR_Level"]
        if row["Overall quality"] != "1" or grade not in set("01234"):
            excluded["quality_or_grade"] += 1
            continue
        path = files[name]
        payload = path.read_bytes()
        if sha(payload) in exact:
            blocked.add(patient)
        with Image.open(path) as im:
            variants, _ = hash_gray(ImageOps.exif_transpose(im).convert("L"))
        if any(np.any(np.bitwise_count(reference ^ np.uint64(h)) <= 4) for h in variants):
            blocked.add(patient)
        candidates.append((patient, grade, path))
    a.output.mkdir(parents=True)
    data, cache = a.output / "data", a.output / "cache"
    data.mkdir()
    (cache / "images").mkdir(parents=True)
    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    for row in old:
        link_or_copy(a.base / "cache" / row["relative_path"], cache / row["relative_path"])
    new = []
    for patient, grade, path in candidates:
        if patient in blocked:
            excluded["overlap_candidate"] += 1
            continue
        image, _, flag = standardize(path.read_bytes())
        if flag != "standardized":
            excluded["standardization_quality"] += 1
            continue
        rel = "images/deepdrid_" + path.stem + ".jpg"
        dst = cache / rel
        if dst.exists():
            raise ValueError("Duplicate output name.")
        image.save(dst, quality=92)
        new.append(dict(relative_path=rel, label=grade, split="train", source_dataset="DeepDRiD_regular_train",
                        sha256=sha(dst.read_bytes())))
    if not new:
        raise ValueError("No eligible DeepDRiD images.")
    with (data / "phase6_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["relative_path", "label", "split", "source_dataset", "sha256"])
        writer.writeheader()
        writer.writerows(old + new)
    digest = sha((data / "phase6_manifest.csv").read_bytes())
    counts = dict(Counter(r["split"] for r in old + new))
    (data / "dataset_index.json").write_text(json.dumps({"portable_manifest_sha256": digest,
        "rows": len(old) + len(new), "split_rows": counts}, indent=2), encoding="utf-8")
    (cache / "prepared.json").write_text(json.dumps({"manifest": digest, "rows": len(old) + len(new)}), encoding="utf-8")
    report = {"source_rows": len(rows), "added_train": len(new), "added_grades": dict(Counter(r["label"] for r in new)),
              "excluded": dict(excluded), "blocked_patients": len(blocked), "split_rows": counts,
              "manifest_sha256": digest, "overlap_screen": "raw pHash variants vs prior original pHash <=4; heuristic",
              "label_scope": "eye-level grade applied to each usable view of that eye",
              "validation_test_unchanged": True}
    (a.output / "intake_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
