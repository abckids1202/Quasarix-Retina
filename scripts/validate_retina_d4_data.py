"""Verify D4 manifest, byte integrity, and unchanged D1 splits without inference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from audit_new_retina_sources import digest


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--d4", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new validation report.")
    base = read_rows(a.d1 / "data/phase6_manifest.csv")
    rows = read_rows(a.d4 / "data/phase6_manifest.csv")
    index = json.loads((a.d4 / "data/dataset_index.json").read_text(encoding="utf-8"))
    manifest_hash = digest(a.d4 / "data/phase6_manifest.csv")
    if manifest_hash != index["portable_manifest_sha256"] or rows[:len(base)] != base:
        raise ValueError("D1 rows or D4 manifest checksum changed.")
    if len({r["relative_path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate output path.")
    added = rows[len(base):]
    if not added or any(r["split"] != "train" or r["source_dataset"] != "FDR26_provisional"
                        or r["label"] not in set("01234") for r in added):
        raise ValueError("Invalid added row.")
    for i, row in enumerate(rows, 1):
        rel = Path(row["relative_path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "images":
            raise ValueError("Unsafe cache path.")
        if digest(a.d4 / "cache" / rel) != row["sha256"]:
            raise ValueError(f"Image checksum mismatch at row {i}.")
        if i % 20000 == 0:
            print(f"Verified {i:,}/{len(rows):,} images.", flush=True)
    result = {"status": "passed", "manifest_sha256": manifest_hash, "images_verified": len(rows),
              "d1_rows_unchanged": len(base), "fdr_train_rows": len(added),
              "fdr_grade_counts": dict(Counter(r["label"] for r in added)),
              "split_counts": dict(Counter(r["split"] for r in rows)), "test_evaluated": False}
    if result["split_counts"] != index["split_rows"] or len(rows) != index["rows"]:
        raise ValueError("Dataset index counts differ.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
