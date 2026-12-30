"""Verify the portable Kaggle bundle without extracting or training."""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle
    index = json.loads((root / "dataset_index.json").read_text(encoding="utf-8-sig"))
    manifest = root / "phase6_manifest.csv"
    if digest(manifest) != index["portable_manifest_sha256"]:
        raise ValueError("Manifest checksum mismatch.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {r["relative_path"]: r["sha256"] for r in rows}
    if len(rows) != index["rows"] or len(expected) != len(rows) or dict(Counter(r["split"] for r in rows)) != index["split_rows"]:
        raise ValueError("Manifest counts or paths differ.")
    if any(r["label"] not in {"0", "1", "2", "3", "4"} for r in rows):
        raise ValueError("Invalid grade.")
    seen = set()
    for archive in index["archives"]:
        path = root / archive["name"]
        if digest(path) != archive["sha256"] or path.stat().st_size != archive["bytes"]:
            raise ValueError(f"Archive checksum mismatch: {path.name}")
        with zipfile.ZipFile(path) as bundle:
            for item in bundle.infolist():
                name = item.filename
                if name in seen or name not in expected or hashlib.sha256(bundle.read(item)).hexdigest() != expected[name]:
                    raise ValueError(f"Invalid image member: {name}")
                seen.add(name)
        print(f"Verified {path.name}; {len(seen):,}/{len(rows):,}", flush=True)
    if seen != set(expected):
        raise ValueError("Some images are missing.")
    for filename, checksum in index["code_sha256"].items():
        if digest(root / filename) != checksum:
            raise ValueError(f"Code checksum mismatch: {filename}")
    for name, key in (("resume_latest.pt", "resume_latest_sha256"), ("resume_best_qwk.pt", "resume_best_sha256")):
        if digest(root / name) != index[key]:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    if "provenance_sha256" in index and digest(root / "phase6_provenance.json") != index["provenance_sha256"]:
        raise ValueError("Provenance checksum mismatch.")
    report = {"status": "passed", "images_verified": len(seen), "archives_verified": len(index["archives"]),
              "split_rows": index["split_rows"], "manifest_sha256": index["portable_manifest_sha256"],
              "code_and_checkpoint_hashes_verified": True, "provenance_verified": "provenance_sha256" in index,
              "test_evaluated": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
