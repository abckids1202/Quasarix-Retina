from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(r"C:\Users\charl\Downloads\Diabetes")
OUT = ROOT / "prepared_for_training"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def images_under(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def add_row(rows: list[dict[str, str]], image: Path, grade: str, source: str, split: str, subject: str = "") -> None:
    grade_int = int(grade)
    if grade_int not in range(5):
        raise ValueError(f"Unexpected grade {grade!r} for {image}")
    if not image.is_file():
        raise FileNotFoundError(image)
    rows.append({
        "image_path": str(image.resolve()),
        "grade": str(grade_int),
        "grade_name": ["no_DR", "mild", "moderate", "severe", "proliferative_DR"][grade_int],
        "source": source,
        "split": split,
        "subject_id": subject,
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    catalog: list[dict[str, str]] = []

    # APTOS: use the already created duplicate-aware, group-aware split plan.
    aptos_manifest = ROOT / "aptos2019-blindness-detection" / "aptos_split_plan" / "aptos-split-manifest.csv"
    aptos_rows = read_csv(aptos_manifest)
    for row in aptos_rows:
        add_row(rows, Path(row["image_path"]), row["grade"], "APTOS_2019", row["split"], row.get("subject_id", ""))
    catalog.append({"dataset": "APTOS 2019", "images": str(len(aptos_rows)), "labels": "grade 0-4", "status": "included", "use": "Existing duplicate-aware train/val/held-out test split; official unlabeled test images excluded."})

    # EyePACS: use only the resized images; the cropped folder is a second rendition.
    eye_root = ROOT / "archive (3)"
    eye_labels = read_csv(eye_root / "trainLabels.csv")
    eye_dir = eye_root / "resized_train" / "resized_train"
    eye_files = {p.stem.lower(): p for p in images_under(eye_dir)}
    eye_missing = 0
    for row in eye_labels:
        key = Path(row["image"]).stem.lower()
        image = eye_files.get(key)
        if image is None:
            eye_missing += 1
            continue
        # All labeled rows are in this source's training partition. We evaluate on APTOS/Moredataset1 holdouts.
        add_row(rows, image, row["level"], "EyePACS", "train", key.rsplit("_", 1)[0] if "_" in key else "")
    catalog.append({"dataset": "EyePACS resized", "images": str(len(eye_labels) - eye_missing), "labels": "grade 0-4", "status": "included" if not eye_missing else "included_with_missing", "use": f"Labeled train source; resized version used; cropped rendition excluded. Unmatched labels: {eye_missing}."})

    # A small separately partitioned five-grade source. Captions and DME labels are deliberately not used.
    more_root = ROOT / "Moredataset1" / "Diabetic Retinopathy"
    more_counts: Counter[str] = Counter()
    more_missing = 0
    split_names = {"train": "train", "valid": "val", "test": "test"}
    for folder, split in split_names.items():
        data_dir = more_root / folder
        annotations = read_csv(data_dir / "annotations.csv")
        image_dir = data_dir / "images"
        for row in annotations:
            image = image_dir / row["Image name"]
            if not image.is_file():
                more_missing += 1
                continue
            add_row(rows, image, row["Retinopathy grade"], "Moredataset1", split)
            more_counts[split] += 1
    catalog.append({"dataset": "Moredataset1 Diabetic Retinopathy", "images": str(sum(more_counts.values())), "labels": "grade 0-4", "status": "included" if not more_missing else "included_with_missing", "use": f"Preserved source train/valid/test partitions; captions and DME labels excluded. Missing image references: {more_missing}."})

    # RetinK labels refer to the local RetinKIMG images. These are its tr* source images;
    # APTOS validation/test are retained as the principal held-out evaluation sets.
    retink_root = ROOT / "Moredataset4" / "ResearchFILES" / "RetinK DR Dataset" / "MMRDR-CFP"
    retink_rows = read_csv(retink_root / "RetinKANNOT.csv")
    retink_count = 0
    retink_missing = 0
    for row in retink_rows:
        image = retink_root / "RetinKIMG" / Path(row["image"]).name
        if not image.is_file():
            retink_missing += 1
            continue
        add_row(rows, image, row["grade"], "RetinK", "train")
        retink_count += 1
    catalog.append({"dataset": "RetinK CFP", "images": str(retink_count), "labels": "grade 0-4", "status": "included" if not retink_missing else "included_with_missing", "use": f"Annotation grades mapped to 0-4; source has no local validation/test partition, so treated as training-only. Missing image references: {retink_missing}."})

    # Catalog all other identified folders/files and record why they are not in the training manifest.
    excluded = [
        ("archive/augmented_resized_V2", "Derived resized/oversampled counterpart to dr_unified_v2; duplicate/augmentation leakage risk."),
        ("archive/dr_unified_v2", "Precombined source provenance is unclear and overlaps the augmented variant; excluded until source-level overlap is audited."),
        ("archive (3)/resized_train_cropped", "Alternative crop of EyePACS; same labeled source as resized_train."),
        ("Moredataset2/aptos_sorted", "Binary APTOS-derived copy; duplicates the APTOS images and discards grades 1-4 detail."),
        ("Moredataset3/BalancedDataset", "Balanced mixed-source set; source identities and overlap are not sufficiently documented to safely merge."),
        ("archive (2)/messidor_data.csv", "Messidor 2 labels exist, but its corresponding image collection is absent here (only 28 unrelated-looking local images)."),
        ("DDR-dataset-master", "Repository contains README/LICENSE only; no local labeled images."),
        ("archive (1)", "SMS/text data; not retinal images."),
        ("archive/Gungor_2018_*.csv", "Literary authorship text data; not retinal images."),
        ("archive (2)/AGAR300(IEEE DataPort)", "Small unrelated image collection; no DR grading labels."),
        ("APTOS test_images", "Official competition test images are unlabeled; cannot be used for supervised training."),
        ("training_runs", "Model checkpoints and reports, not source training images."),
    ]
    for name, reason in excluded:
        p = ROOT / name
        count = len(images_under(p)) if p.exists() and p.is_dir() else 0
        catalog.append({"dataset": name, "images": str(count), "labels": "not suitable/verified", "status": "excluded_pending_or_irrelevant", "use": reason})

    # Validate every candidate image and calculate content hashes so byte-identical copies
    # cannot silently appear in more than one split/source.
    hash_groups: dict[str, list[dict[str, str]]] = {}
    invalid_rows: list[dict[str, str]] = []
    for row in rows:
        image_path = Path(row["image_path"])
        try:
            payload = image_path.read_bytes()
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
            digest = hashlib.sha256(payload).hexdigest()
            row["image_sha256"] = digest
            hash_groups.setdefault(digest, []).append(row)
        except Exception as exc:
            invalid_rows.append({**row, "error": f"{type(exc).__name__}: {exc}"})

    # Keep one copy of identical content, preferring a held-out test image, then validation,
    # then training. Conflicting labels are removed for manual review.
    split_priority = {"test": 0, "val": 1, "train": 2}
    duplicates: list[dict[str, str]] = []
    kept: list[dict[str, str]] = []
    for digest, group in hash_groups.items():
        if len(group) == 1:
            kept.extend(group)
            continue
        ordered = sorted(group, key=lambda r: (split_priority.get(r["split"], 3), r["source"], r["image_path"]))
        conflict = len({r["grade"] for r in group}) > 1
        for index, row in enumerate(ordered):
            duplicates.append({
                "image_sha256": digest,
                "grade_conflict": str(conflict).lower(),
                "resolution": "excluded_label_conflict" if conflict else ("kept" if index == 0 else "excluded_duplicate"),
                **row,
            })
        if not conflict:
            kept.append(ordered[0])
    rows = kept
    rows.sort(key=lambda r: (r["split"], r["source"], r["image_path"].casefold()))

    if duplicates:
        with (OUT / "exact_duplicate_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            fields = ["image_sha256", "grade_conflict", "resolution", "image_path", "grade", "grade_name", "source", "split", "subject_id"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(duplicates)
    if invalid_rows:
        with (OUT / "unreadable_images.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*rows[0].keys(), "error"] if rows else ["error"])
            writer.writeheader()
            writer.writerows(invalid_rows)
    manifest_path = OUT / "combined_five_grade_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_path", "grade", "grade_name", "source", "split", "subject_id", "image_sha256"])
        writer.writeheader()
        writer.writerows(rows)

    catalog_path = OUT / "dataset_catalog.csv"
    with catalog_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "images", "labels", "status", "use"])
        writer.writeheader()
        writer.writerows(catalog)

    split_counts = Counter(r["split"] for r in rows)
    source_counts = Counter(r["source"] for r in rows)
    grade_counts = Counter(r["grade"] for r in rows)
    duplicate_group_stats = {}
    for digest, group in hash_groups.items():
        if len(group) > 1:
            duplicate_group_stats[digest] = {
                "cross_split": len({r["split"] for r in group}) > 1,
                "cross_source": len({r["source"] for r in group}) > 1,
                "grade_conflict": len({r["grade"] for r in group}) > 1,
            }
    summary = {
        "root": str(ROOT),
        "manifest": str(manifest_path),
        "catalog": str(catalog_path),
        "rows": len(rows),
        "unreadable_rows_excluded": len(invalid_rows),
        "exact_duplicate_groups_reviewed": len(set(r["image_sha256"] for r in duplicates)),
        "exact_duplicate_rows_excluded": sum(1 for r in duplicates if r["resolution"].startswith("excluded")),
        "split_counts": dict(split_counts),
        "source_counts": dict(source_counts),
        "grade_counts": dict(sorted(grade_counts.items())),
        "duplicate_groups_cross_split": sum(v["cross_split"] for v in duplicate_group_stats.values()),
        "duplicate_groups_cross_source": sum(v["cross_source"] for v in duplicate_group_stats.values()),
        "duplicate_groups_with_grade_conflict": sum(v["grade_conflict"] for v in duplicate_group_stats.values()),
        "important_limit": "This five-grade manifest requires the included multiclass trainer. Exact byte-level duplicate images were checked and resolved; transformed near-duplicates have not received a perceptual-hash review.",
    }
    (OUT / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Diabetes dataset preparation",
        "",
        f"Prepared {len(rows):,} labeled image rows across {len(source_counts)} candidate sources.",
        "",
        "## Included manifest counts",
        "",
        "| Source | Rows |",
        "|---|---:|",
        *[f"| {name} | {count:,} |" for name, count in sorted(source_counts.items())],
        "",
        "## Split counts",
        "",
        "| Split | Rows |",
        "|---|---:|",
        *[f"| {name} | {count:,} |" for name, count in sorted(split_counts.items())],
        "",
        "## Grade counts",
        "",
        "| Grade | Meaning | Rows |",
        "|---:|---|---:|",
        *[f"| {grade} | {['No DR','Mild','Moderate','Severe','Proliferative DR'][int(grade)]} | {count:,} |" for grade, count in sorted(grade_counts.items())],
        "",
        "## Before training",
        "",
        "The manifest preserves APTOS and Moredataset1 splits, uses EyePACS and RetinK only as training data, and excludes ambiguous derivative/mixed datasets listed in dataset_catalog.csv. No image files were copied or changed.",
        f"Image files were decoded and exact SHA-256 duplicates checked. {len(invalid_rows)} unreadable rows were excluded; {sum(1 for r in duplicates if r['resolution'].startswith('excluded'))} exact duplicate/conflicting-label rows were excluded. {sum(v['cross_split'] for v in duplicate_group_stats.values())} exact duplicate groups crossed split boundaries and were resolved. Transformed near-duplicates still need perceptual review.",
        "Use train_combined_multiclass.py for this five-grade manifest; the existing retina_bench trainer is binary.",
        "",
        "The source annotations were mapped as given; images were not manually relabeled by viewing them. Moredataset1 captions and DME annotations were not used.",
    ]
    (OUT / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
