"""Reopen Phase 2 artifacts and verify row conservation and cross-split links."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq

from prepare_retina_phase2 import ORIENTATIONS, UnionFind, sha256_file
from retina_hash_index import cluster_fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.directory / "gate2_validation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    split_file = args.directory / "phase2_split_manifest.parquet"
    if not split_file.exists():
        raise FileNotFoundError("No proposed split manifest exists; inspect gate2_validation.json.")
    original = {r["image_id"]: r for r in pq.read_table(args.manifest).to_pylist()}
    records = pq.read_table(split_file).to_pylist()
    hashes = pq.read_table(args.directory / "image_hashes.parquet").to_pylist()
    errors = Counter()
    if sha256_file(args.manifest) != report.get("manifest_sha256"):
        errors["input_manifest_changed"] += 1
    ids = [r["image_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(original):
        errors["row_identity_mismatch"] += 1
    hash_by_id = {r["image_id"]: r for r in hashes}
    if len(hash_by_id) != len(hashes) or set(hash_by_id) != set(ids):
        errors["hash_cache_identity_mismatch"] += 1
    seen = {name: {} for name in ("patient_id", "origin_group", "hash_cluster_id", "split_group_id")}
    counts = defaultdict(Counter)
    for row in records:
        key, split = row["image_id"], row["split"]
        if split not in {"train", "val", "test"} or row["label"] not in range(5) or not row["provenance_verified"]:
            errors["invalid_split_or_label"] += 1
        old = original.get(key, {})
        for field in ("label", "sha256", "source_dataset", "raw_path", "origin_group"):
            if row.get(field) != old.get(field):
                errors["changed_" + field] += 1
        if old.get("patient_id") and row.get("patient_id") != old["patient_id"]:
            errors["changed_known_patient_id"] += 1
        cached = hash_by_id.get(key, {})
        if cached.get("sha256") != row["sha256"]:
            errors["hash_cache_sha_mismatch"] += 1
        for field in seen:
            value = row.get(field)
            if value:
                previous = seen[field].setdefault(value, (split, row["split_group_id"]))
                if previous != (split, row["split_group_id"]):
                    errors["cross_group_or_split_" + field] += 1
        counts[split][str(row["label"])] += 1
    for split in ("train", "val", "test"):
        if set(counts[split]) != {"0", "1", "2", "3", "4"}:
            errors["missing_grade_" + split] += 1

    links_checked = {}
    rebuilt = UnionFind(len(records))
    for field in ("phash_variants", "dhash_variants"):
        variants = []
        for row in records:
            values = hash_by_id.get(row["image_id"], {}).get(field, [])
            if len(values) != len(ORIENTATIONS):
                errors["invalid_variant_count"] += 1
            variants.append(values)
        if not errors["invalid_variant_count"]:
            links_checked[field] = cluster_fast(variants, rebuilt, progress=True)
    rebuilt_to_saved, saved_to_rebuilt, rebuilt_splits = {}, {}, {}
    for i, row in enumerate(records):
        root = rebuilt.find(i)
        saved = row["hash_cluster_id"]
        if rebuilt_to_saved.setdefault(root, saved) != saved:
            errors["rebuilt_hash_component_spans_saved_clusters"] += 1
        if saved_to_rebuilt.setdefault(saved, root) != root:
            errors["saved_hash_cluster_differs_from_rebuilt_component"] += 1
        if rebuilt_splits.setdefault(root, row["split"]) != row["split"]:
            errors["cross_split_rebuilt_hash_component"] += 1
    report["disk_verification"] = {"status": "passed" if not errors else "failed", "errors": dict(errors),
                                   "rows_reopened": len(records), "hash_search_stats": links_checked,
                                   "grade_counts_by_split": {k: dict(v) for k, v in counts.items()}}
    group_sizes = Counter(row["split_group_id"] for row in records)
    largest = max(group_sizes.values(), default=0)
    target_impossible = largest > 0.8 * len(records)
    report["balance_assessment"] = {
        "largest_group_rows": largest,
        "largest_group_fraction": largest / len(records) if records else 0,
        "largest_target_fraction": 0.8,
        "target_ruled_out_by_largest_group": target_impossible,
    }
    reasons = []
    if errors:
        reasons.append("Disk verification failed; inspect disk_verification.errors.")
    if target_impossible:
        reasons.append("The largest connected group exceeds the 80% training target; the requested 80/10/10 split is infeasible under the specified grouping rule.")
    report["failure_reasons"] = reasons
    report["status"] = "failed" if reasons else "passed"
    report["usable_for_phase3"] = not reasons
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps({"status": report["status"], "disk_verification": report["disk_verification"]["status"],
                      "balance_assessment": report["balance_assessment"], "failure_reasons": reasons}, indent=2), flush=True)
    if reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
