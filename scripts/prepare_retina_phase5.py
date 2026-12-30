"""Create the Phase 5 manifest, excluding only flagged near-black images."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq

from prepare_retina_phase3 import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new Phase 5 output directory.")
    validation = json.loads((args.phase3 / "phase3_validation.json").read_text(encoding="utf-8"))
    source = args.phase3 / "phase3_standardized_manifest.parquet"
    if validation["status"] != "passed" or file_digest(source) != validation["manifest_sha256"]:
        raise ValueError("Phase 3 validation failed or manifest changed.")
    table = pq.read_table(source)
    rows = table.to_pylist()
    if any(r["quality_flag"] not in ("standardized", "no_detectable_fundus") for r in rows):
        raise ValueError("Unexpected quality flag.")
    keep = [r for r in rows if r["quality_flag"] == "standardized"]
    excluded = [r for r in rows if r["quality_flag"] != "standardized"]
    if len(excluded) != 4 or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Expected four flagged images and unique input IDs.")
    groups = defaultdict(set)
    for r in keep:
        for field in ("split_group_id", "hash_cluster_id", "patient_id", "origin_group"):
            if r.get(field):
                groups[(field, r[field])].add(r["split"])
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError("A known group crosses splits.")
    args.output.mkdir(parents=True)
    pq.write_table(table.from_pylist(keep, schema=table.schema), args.output / "phase5_manifest.parquet", compression="zstd")
    pq.write_table(table.from_pylist(excluded, schema=table.schema), args.output / "excluded_quality_rows.parquet", compression="zstd")
    report = {"status": "passed", "source_sha256": file_digest(source),
              "manifest_sha256": file_digest(args.output / "phase5_manifest.parquet"),
              "input_rows": len(rows), "retained_rows": len(keep), "excluded_rows": len(excluded),
              "split_rows": dict(Counter(r["split"] for r in keep)),
              "excluded_by_split": dict(Counter(r["split"] for r in excluded)),
              "grade_counts_by_split": {s: dict(Counter(str(r["label"]) for r in keep if r["split"] == s)) for s in ("train", "val", "test")},
              "cross_split_known_groups": 0, "reason": "no_detectable_fundus"}
    (args.output / "phase5_manifest_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
