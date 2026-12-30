"""Add path-free Phase 3–5 audit summaries to a Phase 6 upload bundle."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--phase5", type=Path, required=True)
    args = parser.parse_args()
    index_path = args.bundle / "dataset_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    paths = {"phase3": args.phase3 / "phase3_summary.json",
             "phase3_validation": args.phase3 / "phase3_validation.json",
             "phase4": args.phase3 / "phase4_sanity_report.json",
             "phase5": args.phase5 / "phase5_manifest_audit.json"}
    reports = {key: json.loads(path.read_text(encoding="utf-8-sig")) for key, path in paths.items()}
    if reports["phase5"]["manifest_sha256"] != index["source_manifest_sha256"]:
        raise ValueError("Phase 5 audit does not match the bundle.")
    reports["phase3"].pop("image_root", None)
    reports["phase4"].pop("checkpoint", None)
    with (args.bundle / "phase6_manifest.csv").open(newline="", encoding="utf-8") as stream:
        counts = Counter((r["source_dataset"], r["label"]) for r in csv.DictReader(stream))
    provenance = {
        "audit_sha256": {key: digest(path) for key, path in paths.items()},
        "reports": reports,
        "source_grade_counts": {source: {str(grade): counts[source, str(grade)] for grade in range(5)}
                                for source in sorted({source for source, _ in counts})},
        "limitations": ["Unknown patient IDs limit split independence.",
                        "Source label verification was heuristic for inherited labels.",
                        "See local RETINA_PROVENANCE_AUDIT.md for source evidence and limitations."],
        "source_references": [
            "https://www.kaggle.com/c/aptos2019-blindness-detection/data",
            "https://www.kaggle.com/c/diabetic-retinopathy-detection/data",
            "https://figshare.com/articles/dataset/MMRDR/29423747"],
    }
    target = args.bundle / "phase6_provenance.json"
    target.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    index["provenance_sha256"] = digest(target)
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Wrote {target.name}")


if __name__ == "__main__":
    main()
