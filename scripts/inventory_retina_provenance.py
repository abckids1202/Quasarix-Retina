"""Summarize source metadata and filename indicators without printing records."""

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
META_EXTS = {".csv", ".tsv", ".json", ".md", ".txt", ".yaml", ".yml"}
TAG = re.compile(r"(?:^|[_\- .])(aug(?:ment(?:ed|ation)?)?|rot(?:ated|ation)?\d*|flip(?:ped)?|crop(?:ped)?|resize(?:d)?|copy|mirror(?:ed)?)(?=$|[_\- .\d])", re.I)
CATEGORY = re.compile(r"grade|label|level|diagnosis|class|severity|retinopathy|stage|source|split", re.I)
DOC_TERM = re.compile(r"grade|label|level|severity|retinopathy|proliferative|mild|moderate|severe|augment|duplicate|dataset|scale", re.I)


def metadata_summary(path, root):
    result = {"path": str(path.relative_to(root)), "bytes": path.stat().st_size}
    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".tsv"}:
            with path.open(encoding="utf-8-sig", newline="", errors="replace") as stream:
                reader = csv.DictReader(stream, delimiter="\t" if suffix == ".tsv" else ",")
                fields = reader.fieldnames or []
                result["columns"] = fields
                keys = [key for key in fields if CATEGORY.search(key)]
                result["category_columns"] = keys
                if not keys:
                    result["note"] = "No grading/source columns detected; rows not scanned."
                    return result
                counts = {key: Counter() for key in keys}
                overflow = Counter()
                n = 0
                for row in reader:
                    n += 1
                    for key in keys:
                        value = (row.get(key) or "").strip()
                        if value in counts[key] or len(counts[key]) < 100:
                            counts[key][value] += 1
                        else:
                            overflow[key] += 1
                result.update(rows=n, values={k: dict(v) for k, v in counts.items()},
                              values_overflow=dict(overflow))
        elif suffix == ".json":
            if result["bytes"] > 50_000_000:
                result["note"] = "JSON exceeds 50 MB inventory limit; review separately."
            else:
                value = json.loads(path.read_text(encoding="utf-8-sig"))
                result["json_type"] = type(value).__name__
                if isinstance(value, dict):
                    result["keys"] = list(value)[:100]
                elif isinstance(value, list):
                    result["rows"] = len(value)
                    if value and isinstance(value[0], dict):
                        result["keys"] = list(value[0])[:100]
        else:
            content = path.read_text(encoding="utf-8-sig", errors="replace")[:64000]
            result["relevant_excerpt"] = "\n".join(line[:400] for line in content.splitlines() if DOC_TERM.search(line))[:12000]
    except (OSError, ValueError, csv.Error) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def inventory_source(root, directory, parent_metadata):
    folders, tags, prefixes = Counter(), Counter(), Counter()
    metadata = set()
    images = 0
    if not directory.is_dir():
        return {"error": f"Missing directory: {directory}"}
    for current, _, files in os.walk(directory):
        current = Path(current)
        for filename in files:
            path = current / filename
            ext = path.suffix.lower()
            if ext in IMAGE_EXTS:
                images += 1
                folders[current.name] += 1
                matches = list(TAG.finditer(path.stem))
                for match in matches:
                    tags[match.group(1).lower()] += 1
                prefix = re.match(r"^([a-zA-Z]{2,20})[_\-]", path.stem)
                if prefix:
                    prefixes[prefix.group(1).lower()] += 1
            elif ext in META_EXTS:
                metadata.add(path)
    for parent in parent_metadata:
        if parent.is_dir():
            metadata.update(p for p in parent.iterdir() if p.is_file() and p.suffix.lower() in META_EXTS)
    return {"directory": str(directory.relative_to(root)), "image_files": images,
            "direct_parent_names": dict(folders.most_common(100)), "parent_name_distinct": len(folders),
            "filename_tag_counts": dict(tags), "common_filename_prefixes": dict(prefixes.most_common(30)),
            "metadata": [metadata_summary(p, root) for p in sorted(metadata)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    scopes = {
        "archive_augmented_resized_V2": ("archive/augmented_resized_V2", ["archive"]),
        "archive_dr_unified_v2": ("archive/dr_unified_v2", ["archive"]),
        "MMRDR_CFP": ("Moredataset4/ResearchFILES/RetinK DR Dataset/MMRDR-CFP", []),
        "Moredataset3_Dataset3": ("Moredataset3/BalancedDataset", ["Moredataset3"]),
        "Moredataset1": ("Moredataset1/Diabetic Retinopathy", ["Moredataset1"]),
    }
    report = {"scope_notes": {"Moredataset3_Dataset3": "Directory and CSV inventory also include other Moredataset3 sources.",
                              "filename_tags": "Indicators only; absence does not establish no augmentation."}, "sources": {}}
    for source, (relative, parents) in scopes.items():
        print(f"Inventorying {source}...", flush=True)
        report["sources"][source] = inventory_source(root, root / relative, [root / p for p in parents])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Inventory report: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
