"""Add screened DDR training views to the existing DeepDRiD mix."""
import argparse
import csv
import hashlib
import json
import os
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


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--ddr", type=Path, required=True, help="DDR-dataset directory")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Choose a new output folder.")
    with (a.base / "data/phase6_manifest.csv").open(encoding="utf-8", newline="") as f:
        old = list(csv.DictReader(f))
    if Counter(r["split"] for r in old) != {"train": 53293, "val": 6616, "test": 6615}:
        raise ValueError("Unexpected base split.")
    hashes = pq.read_table(ROOT / "artifacts/audits/retina-phase2-20261216-validated/image_hashes.parquet",
                           columns=["phash_variants", "sha256"]).to_pylist()
    ref = [r["phash_variants"][0] for r in hashes]
    exact = {r["sha256"] for r in hashes}
    # Include original DeepDRiD views in the overlap screen.
    deep = Path.home() / "Downloads/Diabetes/DeepDRiD-1.1/DeepDRiD-1.1/regular_fundus_images"
    for split in ("regular-fundus-training", "regular-fundus-validation"):
        for path in (deep / split / "Images").rglob("*.jpg"):
            with Image.open(path) as im:
                ph, _ = hash_gray(ImageOps.exif_transpose(im).convert("L"))
            ref.append(ph[0])
            exact.add(digest(path.read_bytes()))
    ref = np.array(ref, dtype=np.uint64)
    grading = a.ddr / "DR_grading"
    labels = {}
    for line in (grading / "train.txt").read_text(encoding="utf-8-sig").splitlines():
        name, grade = line.split()
        if name in labels or Path(name).name != name:
            raise ValueError("Invalid DDR label key.")
        labels[name] = grade
    paths = list((grading / "train").glob("*.jpg"))
    if len(paths) != len(labels) or {p.name for p in paths} != set(labels):
        raise ValueError("DDR train images and labels do not match.")
    a.output.mkdir(parents=True)
    data, cache = a.output / "data", a.output / "cache"
    data.mkdir()
    (cache / "images").mkdir(parents=True)
    for row in old:
        src, dst = a.base / "cache" / row["relative_path"], cache / row["relative_path"]
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    added, skipped, seen = [], Counter(), set()
    for n, path in enumerate(sorted(paths), 1):
        grade = labels[path.name]
        if grade not in set("01234"):
            skipped["ungradable_or_unknown"] += 1
            continue
        payload = path.read_bytes()
        h = digest(payload)
        if h in exact or h in seen:
            skipped["exact_duplicate"] += 1
            continue
        with Image.open(path) as im:
            ph, _ = hash_gray(ImageOps.exif_transpose(im).convert("L"))
        if any(np.any(np.bitwise_count(ref ^ np.uint64(v)) <= 4) for v in ph):
            skipped["possible_overlap"] += 1
            continue
        image, _, flag = standardize(payload)
        if flag != "standardized":
            skipped["quality"] += 1
            continue
        rel = f"images/ddr_{h}.jpg"
        dst = cache / rel
        image.save(dst, quality=92)
        seen.add(h)
        added.append(dict(relative_path=rel, label=grade, split="train",
                          source_dataset="DDR_official_train", sha256=digest(dst.read_bytes())))
        if n % 1000 == 0:
            print(f"Checked {n:,}/{len(paths):,}", flush=True)
    if not added:
        raise ValueError("No eligible DDR training images.")
    with (data / "phase6_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["relative_path", "label", "split", "source_dataset", "sha256"])
        writer.writeheader()
        writer.writerows(old + added)
    h = digest((data / "phase6_manifest.csv").read_bytes())
    counts = dict(Counter(r["split"] for r in old + added))
    (data / "dataset_index.json").write_text(json.dumps({"portable_manifest_sha256": h,
        "rows": len(old) + len(added), "split_rows": counts}, indent=2), encoding="utf-8")
    (cache / "prepared.json").write_text(json.dumps({"manifest": h}), encoding="utf-8")
    report = {"ddr_train_rows": len(paths), "added": len(added),
              "added_grades": dict(Counter(r["label"] for r in added)), "excluded": dict(skipped),
              "split_rows": counts, "manifest_sha256": h,
              "overlap_screen": "rotated/flipped raw pHash vs prior originals and DeepDRiD <=4; heuristic",
              "ddr_valid_test_used": False}
    (a.output / "intake_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
