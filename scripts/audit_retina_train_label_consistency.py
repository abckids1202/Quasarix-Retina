"""Audit exact-byte label consistency in frozen D1 training rows only."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new report path.")
    with (a.d1 / "data/phase6_manifest.csv").open(encoding="utf-8", newline="") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    table = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                          columns=["image_id", "sha256", "label", "split", "source_dataset",
                                   "patient_id", "provenance_verified", "mapping_rule"]).to_pylist()
    by_id = {r["image_id"]: r for r in table}
    by_hash = defaultdict(list)
    source_counts, patient_counts, rules, extra = Counter(), Counter(), Counter(), Counter()
    for row in train:
        key = Path(row["relative_path"]).stem
        if key not in by_id:
            extra[row["source_dataset"]] += 1
            continue
        original = by_id[key]
        if original["split"] != "train" or int(original["label"]) != int(row["label"]):
            raise ValueError("D1 and group manifest disagree on a training row.")
        by_hash[original["sha256"]].append((row["label"], row["source_dataset"]))
        source_counts[row["source_dataset"]] += 1
        patient_counts[row["source_dataset"]] += bool(original["patient_id"])
        rules[original["mapping_rule"] or "unspecified"] += 1
    conflicts = [g for g in by_hash.values() if len({label for label, _ in g}) > 1]
    report = {"train_rows": len(train), "indexed_original_rows": sum(source_counts.values()),
              "additional_source_rows_not_in_original_index": dict(extra),
              "original_index_rows_by_source": dict(source_counts),
              "with_recorded_patient_id_by_source": dict(patient_counts), "mapping_rules": dict(rules),
              "distinct_raw_hashes": len(by_hash), "duplicate_extra_rows": sum(len(g) - 1 for g in by_hash.values()),
              "conflicting_raw_hash_groups": len(conflicts), "rows_in_conflicting_groups": sum(map(len, conflicts)),
              "conflict_grade_pairs": dict(Counter("/".join(sorted({l for l, _ in g})) for g in conflicts)),
              "test_evaluated": False,
              "limitations": "Exact raw hashes only; DDR and DeepDRiD rows are outside this index. "
                             "A recorded patient ID or provenance flag does not prove clinical label accuracy."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
