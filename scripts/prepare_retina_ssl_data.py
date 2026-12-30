"""Prepare the verified Phase 5 split for local SSL and supervised fine-tuning."""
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
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Choose a new output directory.")
    rows = pq.read_table(ROOT / "artifacts/audits/retina-phase5-20261217/phase5_manifest.parquet").to_pylist()
    if Counter(r["split"] for r in rows) != {"train": 52927, "val": 6616, "test": 6615}:
        raise ValueError("Unexpected split counts.")
    if any(not r["provenance_verified"] or r["label"] not in range(5) for r in rows):
        raise ValueError("Unverified labels.")
    groups = {}
    for r in rows:
        group = r["split_group_id"]
        if not group or groups.setdefault(group, r["split"]) != r["split"]:
            raise ValueError("Missing or overlapping split group.")
    a.output.mkdir(parents=True)
    data, cache = a.output / "data", a.output / "cache"
    data.mkdir()
    (cache / "images").mkdir(parents=True)
    with (data / "phase6_manifest.csv").open("w", newline="", encoding="utf-8") as mf, \
         (a.output / "ssl_train.csv").open("w", newline="", encoding="utf-8") as sf:
        fields = ["relative_path", "label", "split", "source_dataset", "sha256"]
        writer = csv.DictWriter(mf, fields, extrasaction="ignore")
        ssl = csv.DictWriter(sf, ["image_path", "split", "ssl_approved", "overlap_audit_id"])
        writer.writeheader()
        ssl.writeheader()
        for r in rows:
            src = Path(r["standardized_path"])
            if digest(src) != r["standardized_sha256"]:
                raise ValueError(f"Checksum mismatch: {src}")
            rel = f"images/{r['image_id']}.jpg"
            dst = cache / rel
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            writer.writerow(dict(r, relative_path=rel, sha256=r["standardized_sha256"]))
            if r["split"] == "train":
                ssl.writerow(dict(image_path=str(dst.resolve()), split="train", ssl_approved="true",
                                  overlap_audit_id="phase2-retry-phash-20261216"))
    manifest_hash = digest(data / "phase6_manifest.csv")
    (data / "dataset_index.json").write_text(json.dumps({"portable_manifest_sha256": manifest_hash,
        "rows": len(rows), "split_rows": dict(Counter(r["split"] for r in rows))}, indent=2))
    (cache / "prepared.json").write_text(json.dumps({"manifest": manifest_hash}))
    print(f"Prepared {a.output}. SSL contains verified training images only.")


if __name__ == "__main__":
    main()
