"""Build a research-only D4 cache from screened FDR26 training candidates.

The frozen D1 rows remain unchanged. Existing images are hardlinked, never
copied or edited. A partially completed build can be resumed with identical
inputs. No validation or test inference is performed.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import numpy as np
from PIL import Image
from audit_new_retina_sources import digest
from prepare_retina_phase3 import standardize


def prepare_image(task):
    raw, label, expected, cache = task
    raw, cache = Path(raw), Path(cache)
    if digest(raw) != expected:
        raise ValueError("Raw FDR image checksum changed.")
    rel = f"images/fdr_{expected}.jpg"
    dest = cache / rel
    if not dest.exists():
        image, _, flag = standardize(raw.read_bytes())
        if flag != "standardized":
            return None
        gray = np.asarray(image.convert("L"))
        if float(gray.std()) < 8 or float((gray > 10).mean()) < .05:
            return None
        tmp = dest.with_suffix(".tmp")
        image.save(tmp, format="JPEG", quality=92, subsampling=0)
        os.replace(tmp, dest)
    with Image.open(dest) as image:
        if image.size != (512, 512):
            raise ValueError("Unexpected standardized image size.")
        image.verify()
    return {"relative_path": rel, "label": label, "split": "train",
            "source_dataset": "FDR26_provisional", "sha256": digest(dest)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    screen = json.loads((a.screen / "screen_report.json").read_text(encoding="utf-8"))
    source = a.screen / "screened_candidates.csv"
    if digest(source) != screen["screened_candidates_sha256"]:
        raise ValueError("Screened candidates changed.")
    manifest = a.d1 / "data/phase6_manifest.csv"
    if digest(manifest) != screen["d1_manifest_sha256"]:
        raise ValueError("D1 manifest changed.")
    with manifest.open(encoding="utf-8", newline="") as f:
        base = list(csv.DictReader(f))
    if Counter(r["split"] for r in base) != {"train": 56676, "val": 6616, "test": 6615}:
        raise ValueError("Unexpected D1 split.")
    with source.open(encoding="utf-8", newline="") as f:
        candidates = [r for r in csv.DictReader(f) if r["screen_status"] == "candidate"]
    if not candidates or len(candidates) != screen["status_counts"].get("candidate", 0):
        raise ValueError("Unexpected candidate count.")
    if any(r["label"] not in set("01234") for r in candidates):
        raise ValueError("Invalid candidate label.")
    signature = {"d1_manifest_sha256": digest(manifest), "screen_sha256": digest(a.screen / "screen_report.json"),
                 "builder_sha256": digest(Path(__file__)),
                 "standardizer_sha256": digest(ROOT / "scripts/prepare_retina_phase3.py")}
    a.output.mkdir(parents=True, exist_ok=True)
    sig_path = a.output / "build_signature.json"
    if sig_path.exists():
        if json.loads(sig_path.read_text(encoding="utf-8")) != signature:
            raise ValueError("Build inputs changed. Choose a new output directory.")
    else:
        if any(a.output.iterdir()):
            raise ValueError("Output is nonempty without a build signature.")
        sig_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    data, cache = a.output / "data", a.output / "cache"
    data.mkdir(exist_ok=True)
    (cache / "images").mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(base, 1):
        src, dst = a.d1 / "cache" / row["relative_path"], cache / row["relative_path"]
        if not src.is_file():
            raise FileNotFoundError("Missing D1 cache image.")
        if dst.exists():
            if not os.path.samefile(src, dst):
                raise ValueError("Existing D1 link differs.")
        else:
            os.link(src, dst)
        if i % 20000 == 0:
            print(f"Linked {i:,}/{len(base):,} D1 images.", flush=True)
    tasks = [(r["raw_path"], r["label"], r["sha256"], str(cache)) for r in candidates]
    added = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, row in enumerate(pool.map(prepare_image, tasks, chunksize=4), 1):
            if row is not None:
                added.append(row)
            if i % 250 == 0:
                print(f"Standardized {i:,}/{len(tasks):,} FDR candidates.", flush=True)
    if not added:
        raise ValueError("No images passed standardization.")
    manifest_out = data / "phase6_manifest.csv"
    tmp = manifest_out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["relative_path", "label", "split", "source_dataset", "sha256"])
        writer.writeheader()
        writer.writerows(base + added)
    os.replace(tmp, manifest_out)
    h = digest(manifest_out)
    splits = dict(Counter(r["split"] for r in base + added))
    index = {"portable_manifest_sha256": h, "rows": len(base) + len(added), "split_rows": splits}
    (data / "dataset_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    report = {"status": "ready_research_trial", "added": len(added),
              "added_grades": dict(Counter(r["label"] for r in added)),
              "quality_excluded": len(candidates) - len(added), "splits": splits,
              "manifest_sha256": h, "test_evaluated": False,
              "limitations": "FDR26 labels provisionally mapped by stage names; patient IDs unavailable. "
                             "FDR26 is train-only. Hash screening is heuristic."}
    (a.output / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cache / "prepared.json").write_text(json.dumps({"manifest": h, "rows": len(base) + len(added)}), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
