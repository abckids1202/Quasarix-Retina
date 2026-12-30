"""Audit canonical grades and recorded label provenance before preprocessing.

Reads the existing candidate audit and selected manifest without changing either.
The output is a preliminary report, never a launch authorization.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    grades, source_grades, evidence = Counter(), Counter(), Counter()
    dispositions, invalid, unresolved = Counter(), Counter(), Counter()
    selected = 0
    with args.candidate_audit.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"training_disposition", "label_status"}.issubset(reader.fieldnames or []):
            raise ValueError("Candidate audit is missing disposition or label status.")
        for row in reader:
            dispositions[row["training_disposition"] or "missing"] += 1

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"grade", "source", "label_status", "label_source", "split", "image_path"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            selected += 1
            grade = row["grade"].strip()
            source = row["source"].strip() or "missing"
            status = row["label_status"].strip() or "missing"
            label_source = row["label_source"].strip() or "missing"
            if grade not in {"0", "1", "2", "3", "4"}:
                invalid[grade or "missing"] += 1
            else:
                grades[grade] += 1
            source_grades[(source, grade or "missing")] += 1
            evidence[(source, status, label_source)] += 1
            # These statuses explicitly indicate unresolved source provenance.
            if status.startswith("provisional") or status not in {"verified_source_label", "verified_inherited_label"}:
                unresolved[(source, status, label_source)] += 1

    for name, header, counts in (
        ("source_grade_counts.csv", ["source", "grade", "count"], source_grades),
        ("label_evidence.csv", ["source", "label_status", "label_source", "count"], evidence),
    ):
        with (args.output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for key, count in sorted(counts.items()):
                writer.writerow([*key, count])

    failures = []
    if invalid or set(grades) != {"0", "1", "2", "3", "4"}:
        failures.append("Selected manifest has invalid/missing grades or lacks a canonical grade.")
    if unresolved:
        failures.append("Canonical source-to-grade mapping is unverified for rows with provisional or unknown label provenance.")
    report = {
        "phase": 1, "status": "failed" if failures else "passed_metadata_checks",
        "manifest": str(args.manifest.resolve()), "candidate_audit": str(args.candidate_audit.resolve()),
        "selected_rows": selected, "grade_counts": dict(sorted(grades.items())),
        "invalid_grade_counts": dict(invalid), "candidate_dispositions": dict(sorted(dispositions.items())),
        "unverified_provenance_rows": sum(unresolved.values()),
        "unverified_provenance_by_source": dict(sorted(Counter({
            source: sum(n for (s, _, _), n in unresolved.items() if s == source)
            for source, _, _ in unresolved
        }).items())),
        "failures": failures,
        "limitations": ["Uses recorded provenance; original grading rubrics were not independently verified.",
                        "Image headers, hashes and patient separation have not been rechecked in this metadata audit."],
    }
    (args.output / "phase1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
