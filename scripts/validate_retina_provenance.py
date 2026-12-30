"""Validate the two provenance Parquet tables and export source/grade counts."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, help="Optional lineage check output directory")
    args = parser.parse_args()
    report_path = args.directory / "gate1_validation.json"
    counts_path = args.directory / "verified_vs_quarantined_by_source_grade.csv"
    if report_path.exists() or counts_path.exists():
        raise FileExistsError("Validation outputs already exist.")
    counts, errors, ids = Counter(), Counter(), set()
    for filename, expected in (("master_manifest.parquet", True), ("quarantine_provenance.parquet", False)):
        file = pq.ParquetFile(args.directory / filename)
        columns = ["image_id", "source_dataset", "label", "observed_grade", "provenance_verified", "mapping_rule", "provenance_note"]
        for batch in file.iter_batches(batch_size=8192, columns=columns):
            for row in batch.to_pylist():
                if row["image_id"] in ids:
                    errors["duplicate_image_id"] += 1
                ids.add(row["image_id"])
                if row["provenance_verified"] is not expected:
                    errors["wrong_provenance_flag"] += 1
                if expected and (row["label"] not in range(5) or not row["mapping_rule"] or not row["provenance_note"]):
                    errors["invalid_verified_label_or_evidence"] += 1
                if not expected and row["label"] is not None:
                    errors["quarantined_label_not_null"] += 1
                counts[(row["source_dataset"], expected, row["observed_grade"])] += 1
    summary = json.loads((args.directory / "provenance_summary.json").read_text(encoding="utf-8"))
    if sum(counts.values()) != summary["selected_rows"]:
        errors["row_count_mismatch"] += 1
    verified = sum(n for (_, flag, _), n in counts.items() if flag)
    if verified != summary["verified_rows"]:
        errors["verified_count_mismatch"] += 1
    with counts_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "observed_grade", "verified_rows", "quarantined_rows"])
        for source in sorted({source for source, _, _ in counts}):
            for grade in range(5):
                writer.writerow([source, grade, counts[(source, True, grade)], counts[(source, False, grade)]])
    report = {"status": "passed_verified_subset" if not errors and verified else "failed",
              "selected_rows": sum(counts.values()), "verified_rows": verified,
              "quarantined_rows": sum(n for (_, flag, _), n in counts.items() if not flag),
              "verified_grade_counts": {str(g): sum(n for (_, flag, grade), n in counts.items() if flag and grade == g) for g in range(5)},
              "errors": dict(errors), "phase2_started": False,
              "limitations": "Gate 1 validates recorded mappings and table integrity only. It does not establish patient independence or eliminate duplicates."}
    if args.lineage:
        transform_counts = Counter()
        with (args.lineage / "lineage_matches.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["passed"] == "True":
                    transform_counts[(row["source"], row["transform"])] += 1
        report["matched_transform_candidates"] = [
            {"source": source, "transform": transform, "count": n}
            for (source, transform), n in sorted(transform_counts.items())
        ]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
