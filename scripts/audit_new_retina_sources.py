"""Summarize newly downloaded retinal sources without changing or training on them."""
import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def spreadsheet_rows(path):
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in e.findall(".//m:t", ns))
                       for e in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
        rows = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:sheetData/m:row", ns):
            values = {}
            for cell in row.findall("m:c", ns):
                col = re.match(r"[A-Z]+", cell.get("r", "")).group()
                value = cell.find("m:v", ns)
                value = value.text if value is not None else "".join(t.text or "" for t in cell.findall(".//m:t", ns))
                if cell.get("t") == "s" and value:
                    value = strings[int(value)]
                if value:
                    values[col] = value
            if values:
                rows.append(values)
    return [dict((rows[0][col], value) for col, value in row.items()) for row in rows[1:]]


def image_summary(items, old_hashes):
    # items are (path, provisional grade). No filenames or patient fields are emitted.
    groups = defaultdict(Counter)
    counts = Counter()
    old = Counter()
    for path, grade in items:
        h = digest(path)
        groups[h][str(grade)] += 1
        counts[str(grade)] += 1
        if h in old_hashes:
            old[old_hashes[h]] += 1
    return {"images": sum(counts.values()), "grade_or_level_counts": dict(counts),
            "unique_sha256": len(groups), "duplicate_extra_rows": sum(sum(g.values()) - 1 for g in groups.values()),
            "conflicting_label_hash_groups": sum(len(g) > 1 for g in groups.values()),
            "conflicting_label_rows": sum(sum(g.values()) for g in groups.values() if len(g) > 1),
            "unambiguous_unique_by_label": dict(Counter(next(iter(g)) for g in groups.values() if len(g) == 1)),
            "exact_matches_to_legacy_audit_by_source": dict(old)}, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--legacy-audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new report path.")
    old = {}
    with args.legacy_audit.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("sha256"):
                old[row["sha256"]] = row.get("source", "unknown")
    rows = spreadsheet_rows(args.root / "metadata_classification_DR.xlsx")
    labels = {r["image_id"]: r["classe"] for r in rows}
    files = list((args.root / "Fundus_FDR26" / "images").glob("*.jpg"))
    joined = [(f, labels[f.stem]) for f in files if f.stem in labels and labels[f.stem] in set("01234")]
    fdr, fdr_groups = image_summary(joined, old)
    fdr.update({"metadata_rows": len(rows), "unique_metadata_ids": len(labels), "image_files": len(files),
                "exact_id_joins": len(joined), "unmatched_metadata": len(set(labels) - {f.stem for f in files}),
                "unmatched_images": len({f.stem for f in files} - set(labels)),
                "metadata_md5_matches_zenodo_v3": digest(args.root / "metadata_classification_DR.xlsx", "md5") == "128b725a17177d38e419993c423ad4b9"})
    bm_root = args.root / "Bangladesh Multi-Disease Retinal Dataset (BMRD)"
    bm_items = [(f, f.parent.name) for f in bm_root.rglob("*.jpg") if f.parent.parent.parent.name == "DR"]
    bm, bm_groups = image_summary(bm_items, old)
    all_bm, all_bm_groups = image_summary([(f, "/".join(f.relative_to(bm_root).parts[1:2]))
                                         for f in bm_root.rglob("*.jpg")], old)
    sr_root = args.root / "DR-image-dataset-main"
    sr_map = {"1 - No DR": 0, "2 - Mild DR without maculopathy": 1, "3 - Mild DR with maculopathy": 1,
              "4 - Moderate DR without maculopathy": 2, "5 - Moderate DR with maculopathy": 2,
              "6 - Severe DR without maculopathy": 3, "7 - Severe DR with maculopathy": 3,
              "8 - PDR without maculopathy": 4, "9 - PDR with maculopathy": 4}
    sr_files = list(sr_root.rglob("*.jpg"))
    sr, sr_groups = image_summary([(f, sr_map[f.parent.name]) for f in sr_files if f.parent.name in sr_map], old)
    sr["excluded_unmapped_files"] = sum(f.parent.name not in sr_map for f in sr_files)
    result = {"fdr26": fdr, "bmrd_dr_levels_unmapped": bm, "bmrd_all_disease_folders": all_bm,
              "srahim_provisional_mapping": sr, "new_source_exact_hash_overlap": {
                  "fdr_bmrd": len(fdr_groups.keys() & bm_groups.keys()),
                  "fdr_srahim": len(fdr_groups.keys() & sr_groups.keys()),
                  "bmrd_srahim": len(bm_groups.keys() & sr_groups.keys())},
              "limitations": "Exact SHA-256 only; legacy audit predates DDR/DeepDRiD additions. No patient grouping or clinical scale equivalence established."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
