"""Resolve recorded labels against source annotations and write separate Parquet tables.

No labels are inferred from numeric folders. Existing visual matches are evidence
for candidate lineage only; inherited labels also require a matching source ID.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow as pa
import pyarrow.parquet as pq

MMRDR_README_MD5 = "d524d3de74771c04c3e29e6daa7311b5"
MMRDR_EXPECTED = {"0": 6579, "1": 1302, "2": 1959, "3": 603, "4": 675}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def normalized_id(value):
    stem = Path(str(value)).stem.casefold()
    return re.sub(r"_(crop|cropped)$", "", re.sub(r"-600$", "", stem))


def valid_grade(value):
    return int(value) if str(value) in {"0", "1", "2", "3", "4"} else None


def patient_key(row):
    subject = row.get("subject_id") or ""
    if not subject:
        return None
    namespace = "EyePACS" if row.get("identity_group_id", "").startswith("EYEPACS_PATIENT:") else row["source"]
    return f"{namespace}:{subject}"


def load_labels(path, image_col, grade_col):
    labels, conflicts = {}, set()
    for row in rows(path):
        key, grade = normalized_id(row[image_col]), valid_grade(row[grade_col])
        if key in labels and labels[key] != grade:
            conflicts.add(key)
        labels[key] = grade
    for key in conflicts:
        labels.pop(key, None)
    return labels, len(conflicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True, help="Output of verify_retina_lineage.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.root
    aptos, aptos_conflicts = load_labels(root / "aptos2019-blindness-detection/train.csv", "id_code", "diagnosis")
    eyes, eye_conflicts = load_labels(root / "archive (3)/trainLabels.csv", "image", "level")
    cropped, crop_conflicts = load_labels(root / "archive (3)/trainLabels_cropped.csv", "image", "level")
    mmr_path = root / "Moredataset4/ResearchFILES/RetinK DR Dataset/MMRDR-CFP/RetinKANNOT.csv"
    mmr, mmr_conflicts = load_labels(mmr_path, "image", "grade")
    mmr_counts = Counter(str(v) for v in mmr.values())
    readme = args.evidence / "MMRDR_official_README.md"
    readme_valid = hashlib.md5(readme.read_bytes()).hexdigest() == MMRDR_README_MD5
    mmr_schema_valid = readme_valid and not mmr_conflicts and dict(mmr_counts) == MMRDR_EXPECTED
    direct = {"APTOS_2019": aptos, "EyePACS": eyes, "MMRDR_CFP": mmr if mmr_schema_valid else {}}

    # Reference hashes and source IDs come from the original audited inventory.
    anchors_by_hash, anchors_by_identity = {}, {}
    ambiguous_hashes = set()
    audit_path = args.prepared / "full_candidate_audit.csv"
    for row in rows(audit_path):
        source = row["source"]
        if source not in direct or row["read_status"] != "readable":
            continue
        image_id = normalized_id(row["source_image_id"] or row["image_path"])
        grade = valid_grade(row["grade"])
        if grade is None or direct[source].get(image_id) != grade:
            continue
        if source != "MMRDR_CFP" and row["label_status"] != "verified_source_label":
            continue
        anchor = (source, image_id, grade)
        if row["sha256"]:
            previous = anchors_by_hash.get(row["sha256"])
            if previous and previous[2] != grade:
                ambiguous_hashes.add(row["sha256"])
            anchors_by_hash[row["sha256"]] = anchor
        anchors_by_identity[(source, image_id)] = anchor
    for sha in ambiguous_hashes:
        anchors_by_hash.pop(sha, None)

    # Only transfer labels from independently checked source annotations after
    # the higher-resolution lineage comparison passes.
    matched_hashes, lineage_conflicts = defaultdict(set), set()
    for row in rows(args.lineage / "lineage_matches.csv"):
        sha = row["candidate_sha256"]
        if row["reason"] == "grade_conflict":
            lineage_conflicts.add(sha)
        if row["passed"] != "True" or float(row["correlation"] or 0) < 0.998:
            continue
        grade = valid_grade(row["reference_grade"])
        anchor = (row["reference_source"], row["reference_image_id"], grade)
        if anchors_by_identity.get(anchor[:2]) == anchor and anchors_by_hash.get(row["reference_sha256"], (None, None, None))[2] == grade:
            matched_hashes[sha].add(anchor)

    schema = pa.schema([
        ("image_id", pa.string()), ("source_dataset", pa.string()), ("raw_path", pa.string()),
        ("patient_id", pa.string()), ("source_image_id", pa.string()), ("label", pa.int8()),
        ("observed_grade", pa.int8()), ("provenance_verified", pa.bool_()),
        ("mapping_rule", pa.string()), ("provenance_note", pa.string()),
        ("origin_group", pa.string()), ("origin_group_evidence", pa.string()),
        ("sha256", pa.string()), ("split", pa.string()), ("previous_label_status", pa.string()),
        ("previous_label_source", pa.string()),
    ])
    args.output.mkdir(parents=True)
    writers = {state: pq.ParquetWriter(args.output / filename, schema, compression="zstd")
               for state, filename in ((True, "master_manifest.parquet"), (False, "quarantine_provenance.parquet"))}
    buffers = {True: [], False: []}
    counts, source_counts, notes = Counter(), Counter(), Counter()
    visual_sizes, visual_sources = Counter(), defaultdict(set)
    source_names = {"APTOS_2019": "APTOS_2019", "EyePACS": "EyePACS"}

    def resolve(row):
        source, grade = row["source"], valid_grade(row["grade"])
        image_id, sha = normalized_id(row["source_image_id"] or row["image_path"]), row["sha256"]
        if grade is None:
            return False, "", "Invalid or missing grade.", None, "unresolved"
        if source in direct and direct[source].get(image_id) == grade:
            rule = {"APTOS_2019": "APTOS train.csv diagnosis: identity 0-4",
                    "EyePACS": "EyePACS trainLabels.csv level: identity 0-4",
                    "MMRDR_CFP": "MMRDR CFP grade: 0 No DR, 1 mild NPDR, 2 moderate NPDR, 3 severe NPDR, 4 PDR"}[source]
            note = ("Local CFP image ID and grade match; official MMRDR schema and grade distribution agree. "
                    "Official per-image CSV was not independently compared." if source == "MMRDR_CFP" else
                    "Image ID and grade match the local source annotation.")
            return True, rule, note, f"{source}:{image_id}", "source_annotation_id"
        if source == "EyePACS_cropped" and cropped.get(image_id) == grade and eyes.get(image_id) == grade:
            return True, "EyePACS cropped and original CSV level: identity 0-4", "Matching image ID and grade in both EyePACS annotation tables.", f"EyePACS:{image_id}", "source_annotation_id"
        anchor = anchors_by_hash.get(sha)
        if anchor and anchor[2] == grade:
            return True, f"Exact SHA-256 alias of {anchor[0]} grade", "Exact file hash and source annotation agree.", f"{anchor[0]}:{anchor[1]}", "exact_sha256_anchor"
        matches = matched_hashes.get(sha, set())
        group = row.get("identity_group_id", "")
        expected_source = "APTOS_2019" if group.startswith("APTOS_IMAGE:") else "EyePACS" if group.startswith("EYEPACS_PATIENT:") else ""
        linked = [a for a in matches if a[0] == expected_source and a[1] == image_id and a[2] == grade]
        if sha not in lineage_conflicts and linked and {a[2] for a in matches} == {grade}:
            anchor = sorted(linked)[0]
            return True, f"Inherited {anchor[0]} annotation grade 0-4", "Source ID and high-correlation image alignment agree; visual matching is heuristic.", f"{anchor[0]}:{anchor[1]}", "source_id_and_aligned_image"
        if matches or sha in lineage_conflicts:
            return False, "", "Image similarity suggests a candidate, but source ID or grade is not sufficiently corroborated.", None, "unresolved"
        return False, "", "Source grading rule or image-to-source lineage is unresolved; original candidate grade retained for review.", None, "unresolved"

    try:
        for row in rows(args.prepared / "full_training_manifest.csv"):
            verified, rule, note, resolved_origin, origin_evidence = resolve(row)
            grade = valid_grade(row["grade"])
            group = row.get("visual_group_id", "")
            origin = resolved_origin or (f"candidate_visual_{group}" if group else f"sha256_{row['sha256']}")
            visual_sizes[origin] += 1
            visual_sources[origin].add(row["source"])
            record = {"image_id": hashlib.sha256(row["image_path"].casefold().encode()).hexdigest(),
                      "source_dataset": row["source"], "raw_path": row["image_path"],
                      "patient_id": patient_key(row),
                      "source_image_id": row.get("source_image_id") or None,
                      "label": grade if verified else None, "observed_grade": grade,
                      "provenance_verified": verified, "mapping_rule": rule, "provenance_note": note,
                      "origin_group": origin, "origin_group_evidence": origin_evidence if verified else "prior_hash_id_or_phash_cluster_candidate",
                      "sha256": row["sha256"], "split": row["split"], "previous_label_status": row["label_status"],
                      "previous_label_source": row["label_source"]}
            buffers[verified].append(record)
            if len(buffers[verified]) >= 8192:
                writers[verified].write_table(pa.Table.from_pylist(buffers[verified], schema=schema))
                buffers[verified].clear()
            counts[(verified, str(grade))] += 1
            source_counts[(row["source"], verified, str(grade))] += 1
            notes[(row["source"], verified, note)] += 1
        for state in (True, False):
            if buffers[state]:
                writers[state].write_table(pa.Table.from_pylist(buffers[state], schema=schema))
    finally:
        for writer in writers.values():
            writer.close()

    def counts_json(counter, names):
        return [dict(zip(names, key), count=n) for key, n in sorted(counter.items(), key=lambda x: str(x[0]))]

    report = {"selected_rows": sum(counts.values()), "verified_rows": sum(n for (v, _), n in counts.items() if v),
              "quarantined_rows": sum(n for (v, _), n in counts.items() if not v),
              "counts_by_grade": counts_json(counts, ("provenance_verified", "observed_grade")),
              "counts_by_source_grade": counts_json(source_counts, ("source", "provenance_verified", "observed_grade")),
              "notes": counts_json(notes, ("source", "provenance_verified", "note")),
              "source_annotation_conflicts": {"APTOS": aptos_conflicts, "EyePACS": eye_conflicts,
                                               "EyePACS_cropped": crop_conflicts, "MMRDR": mmr_conflicts},
              "mmrdr_readme_checksum_matches_figshare": readme_valid, "mmrdr_grade_distribution_matches": dict(mmr_counts) == MMRDR_EXPECTED,
              "mmrdr_readme_url": "https://figshare.com/articles/dataset/MMRDR/29423747",
              "mmrdr_paper_url": "https://www.nature.com/articles/s41597-026-07005-9",
              "origin_groups_with_multiple_selected_rows": sum(n > 1 for n in visual_sizes.values()),
              "origin_groups_spanning_sources": sum(len(s) > 1 for s in visual_sources.values()),
              "limitations": ["MMRDR local annotation schema and distribution match the official documentation; the official archive's per-image CSV was not independently byte-compared.",
                              "Inherited labels require an exact hash or both a source-ID link and high-correlation image alignment. Visual matching is heuristic.",
                              "Verified origin groups use annotated source IDs; unresolved groups reuse prior filename/identity/hash candidate clusters and do not prove original-image or patient identity.",
                              "Only the previous selected manifest was resolved. Excluded candidates remain in full_candidate_audit.csv.",
                              "No new split, preprocessing or training was performed."]}
    for filename, expected in (("master_manifest.parquet", report["verified_rows"]),
                               ("quarantine_provenance.parquet", report["quarantined_rows"])):
        if pq.ParquetFile(args.output / filename).metadata.num_rows != expected:
            raise RuntimeError(f"Parquet row-count verification failed for {filename}")
    (args.output / "provenance_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected_rows", "verified_rows", "quarantined_rows", "counts_by_grade",
                                             "origin_groups_with_multiple_selected_rows", "origin_groups_spanning_sources")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
