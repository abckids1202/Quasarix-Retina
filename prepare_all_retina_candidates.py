"""Build a traceable five-grade manifest from every labeled fundus candidate.

Images and source annotation files stay in place. This writes a complete
candidate register, an explicit exclusion log, and a grouped train/val/test
manifest to a separate output directory. Exact duplicate aliases are retained
in the training manifest by default so the user can train the full candidate
pool, but they are grouped into one split and reported for visibility.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image


DEFAULT_ROOT = Path(r"C:\Users\charl\Downloads\Diabetes")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GRADE_NAMES = {0: "No_DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferate_DR"}
FOLDER_GRADES = {
    "0": 0,
    "no_dr": 0,
    "no dr": 0,
    "normal": 0,
    "1": 1,
    "mild": 1,
    "2": 2,
    "moderate": 2,
    "3": 3,
    "severe": 3,
    "4": 4,
    "proliferate_dr": 4,
    "proliferative_dr": 4,
    "proliferative": 4,
    "pdr": 4,
}
CANDIDATE_FIELDS = [
    "image_path",
    "grade",
    "source",
    "label_status",
    "label_source",
    "observed_grade",
    "observed_grade_source",
    "original_split",
    "subject_id",
    "source_image_id",
    "identity_group_id",
    "sha256",
    "read_status",
    "training_disposition",
    "split",
    "split_group_id",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def images_under(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(
        (p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: str(p).casefold(),
    )


def normalize_id(value: str | Path) -> str:
    stem = Path(str(value)).stem.casefold()
    stem = re.sub(r"-600$", "", stem)
    stem = re.sub(r"_(crop|cropped)$", "", stem)
    return stem


def grade_from_folder(value: str) -> int | None:
    return FOLDER_GRADES.get(value.strip().casefold())


def folder_grade(path: Path, stop_at: Path) -> int | None:
    current = path.parent
    stop_at = stop_at.resolve()
    while True:
        grade = grade_from_folder(current.name)
        if grade is not None:
            return grade
        if current.resolve() == stop_at or current.parent == current:
            return None
        current = current.parent


def original_split(path: Path) -> str:
    for part in reversed(path.parts):
        value = part.casefold()
        if value in {"train", "training"}:
            return "train"
        if value in {"val", "valid", "validation"}:
            return "val"
        if value in {"test", "testing"}:
            return "test"
    return "unknown"


def eye_group(image_id: str) -> str:
    image_id = normalize_id(image_id)
    match = re.match(r"^(\d+)(?:_(left|right))?$", image_id)
    if match:
        return f"EYEPACS_PATIENT:{match.group(1)}"
    return f"EYEPACS_IMAGE:{image_id}"


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = bytearray(size)

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def source_match(image_id: str, aptos_labels: dict[str, int], eye_labels: dict[str, int]):
    key = normalize_id(image_id)
    if key in aptos_labels:
        return "APTOS_2019", aptos_labels[key], f"APTOS_IMAGE:{key}", ""
    if key in eye_labels:
        return "EyePACS", eye_labels[key], eye_group(key), eye_group(key).split(":", 1)[1]
    return "", None, "", ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT / "prepared_all_candidates",
        help="Separate output directory; does not overwrite prepared_for_training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output == (root / "prepared_for_training").resolve():
        raise ValueError("Refusing to overwrite the current 51.9k manifest directory.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Choose a new --output path.")
    output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []

    def add(
        image: Path,
        grade: int,
        source: str,
        *,
        status: str,
        label_source: str,
        group: str = "",
        subject_id: str = "",
        source_image_id: str = "",
        observed_grade: int | str = "",
        observed_grade_source: str = "",
        old_split: str = "unknown",
    ) -> None:
        if grade not in range(5):
            raise ValueError(f"Grade must be 0-4; got {grade} at {image}")
        rows.append(
            {
                "image_path": str(image.resolve()),
                "grade": str(grade),
                "source": source,
                "label_status": status,
                "label_source": label_source,
                "observed_grade": str(observed_grade),
                "observed_grade_source": observed_grade_source,
                "original_split": old_split,
                "subject_id": subject_id,
                "source_image_id": source_image_id or normalize_id(image),
                "identity_group_id": group or f"{source}:IMAGE:{normalize_id(image)}",
                "sha256": "",
                "read_status": "pending",
                "training_disposition": "candidate",
                "split": "",
                "split_group_id": "",
            }
        )

    aptos_root = root / "aptos2019-blindness-detection"
    aptos_rows = read_csv(aptos_root / "train.csv")
    aptos_labels = {normalize_id(r["id_code"]): int(r["diagnosis"]) for r in aptos_rows}
    aptos_image_map = {normalize_id(p): p for p in images_under(aptos_root / "train_images")}
    aptos_split_map: dict[str, str] = {}
    aptos_split = aptos_root / "aptos_split_plan" / "aptos-split-manifest.csv"
    if aptos_split.exists():
        aptos_split_map = {
            normalize_id(row.get("image_path", "")): row.get("split", "unknown")
            for row in read_csv(aptos_split)
        }
    for row in aptos_rows:
        image_id = normalize_id(row["id_code"])
        image = aptos_image_map.get(image_id)
        if image is None:
            missing.append({"source": "APTOS_2019", "image_id": image_id, "reason": "label_row_missing_image"})
            continue
        add(image, int(row["diagnosis"]), "APTOS_2019", status="verified_source_label", label_source="train.csv", group=f"APTOS_IMAGE:{image_id}", old_split=aptos_split_map.get(image_id, "unknown"))

    eye_root = root / "archive (3)"
    eye_labels_rows = read_csv(eye_root / "trainLabels.csv")
    eye_labels = {normalize_id(r["image"]): int(r["level"]) for r in eye_labels_rows}
    eye_original_map = {normalize_id(p): p for p in images_under(eye_root / "resized_train")}
    for row in eye_labels_rows:
        image_id = normalize_id(row["image"])
        image = eye_original_map.get(image_id)
        if image is None:
            missing.append({"source": "EyePACS", "image_id": image_id, "reason": "label_row_missing_resized_image"})
            continue
        group = eye_group(image_id)
        add(image, int(row["level"]), "EyePACS", status="verified_source_label", label_source="trainLabels.csv", group=group, subject_id=group.split(":", 1)[1], old_split="source_train")

    cropped_labels_path = eye_root / "trainLabels_cropped.csv"
    cropped_rows = read_csv(cropped_labels_path) if cropped_labels_path.exists() else []
    eye_cropped_map = {normalize_id(p): p for p in images_under(eye_root / "resized_train_cropped")}
    for row in cropped_rows:
        image_id = normalize_id(row["image"])
        image = eye_cropped_map.get(image_id)
        if image is None:
            missing.append({"source": "EyePACS_cropped", "image_id": image_id, "reason": "label_row_missing_cropped_image"})
            continue
        grade = int(row["level"])
        original_grade = eye_labels.get(image_id)
        status = "verified_inherited_label" if original_grade == grade else "conflict"
        add(image, original_grade if original_grade is not None else grade, "EyePACS_cropped", status=status, label_source="trainLabels_cropped.csv joined to EyePACS ID", group=eye_group(image_id), subject_id=eye_group(image_id).split(":", 1)[1], observed_grade=grade, observed_grade_source="trainLabels_cropped.csv", old_split="source_train")

    more1_root = root / "Moredataset1" / "Diabetic Retinopathy"
    for folder, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        annotation_path = more1_root / folder / "annotations.csv"
        if not annotation_path.exists():
            continue
        for row in read_csv(annotation_path):
            image = more1_root / folder / "images" / row["Image name"]
            if not image.is_file():
                missing.append({"source": "Moredataset1", "image_id": row["Image name"], "reason": "annotation_row_missing_image"})
                continue
            image_id = normalize_id(image)
            add(image, int(row["Retinopathy grade"]), "Moredataset1", status="provisional_source_label", label_source=f"{folder}/annotations.csv", group=f"MOREDATASET1_IMAGE:{image_id}", source_image_id=image_id, old_split=split)

    more2_root = root / "Moredataset2" / "aptos_sorted"
    for image in images_under(more2_root):
        image_id = normalize_id(image)
        canonical = aptos_labels.get(image_id)
        observed = grade_from_folder(image.parent.name)
        if canonical is None:
            if observed is None:
                missing.append({"source": "Moredataset2", "image_id": image_id, "reason": "no_APTOS_join_or_grade_folder"})
                continue
            grade, status, group = observed, "provisional_folder_label", f"MOREDATASET2_IMAGE:{image_id}"
        else:
            grade, status, group = canonical, "verified_inherited_label", f"APTOS_IMAGE:{image_id}"
        add(image, grade, "Moredataset2", status=status, label_source="APTOS train.csv by exact image ID" if canonical is not None else "folder label", group=group, source_image_id=image_id, observed_grade=observed if observed is not None else "", observed_grade_source="class folder; not trusted when APTOS ID matches", old_split="source_copy")

    more3_root = root / "Moredataset3"
    more3_csv = more3_root / "balanced_train.csv"
    more3_images = {p.name.casefold(): p for p in images_under(more3_root / "BalancedDataset")}
    for row in read_csv(more3_csv):
        image = more3_images.get(row["filename"].casefold())
        if image is None:
            missing.append({"source": f"Moredataset3_{row['source']}", "image_id": row["image_id"], "reason": "annotation_row_missing_image"})
            continue
        label = int(row["level"])
        origin = row["source"].casefold()
        canonical_source, canonical_grade, canonical_group, subject = source_match(row["image_id"], aptos_labels, eye_labels)
        if origin == "dataset1" and canonical_source == "APTOS_2019":
            grade, status, group, label_source = canonical_grade, ("verified_inherited_label" if canonical_grade == label else "conflict"), canonical_group, "APTOS train.csv by source ID"
        elif origin == "dataset2" and canonical_source == "EyePACS":
            grade, status, group, label_source = canonical_grade, ("verified_inherited_label" if canonical_grade == label else "conflict"), canonical_group, "EyePACS trainLabels.csv by source ID"
        else:
            grade, status, group, label_source = label, "provisional_source_label", f"MOREDATASET3:{origin}:{normalize_id(row['image_id'])}", "balanced_train.csv level"
        add(image, grade, f"Moredataset3_{row['source']}", status=status, label_source=label_source, group=group, subject_id=subject, source_image_id=row["image_id"], observed_grade=label, observed_grade_source="balanced_train.csv level", old_split="source_mixed")

    mmrdr_root = root / "Moredataset4" / "ResearchFILES" / "RetinK DR Dataset" / "MMRDR-CFP"
    mmrdr_csv = mmrdr_root / "RetinKANNOT.csv"
    for row in read_csv(mmrdr_csv):
        image = mmrdr_root / "RetinKIMG" / Path(row["image"]).name
        if not image.is_file():
            missing.append({"source": "MMRDR_CFP", "image_id": row["image"], "reason": "annotation_row_missing_image"})
            continue
        image_id = normalize_id(image)
        add(image, int(row["grade"]), "MMRDR_CFP", status="provisional_source_label", label_source="RetinKANNOT.csv grade", group=f"MMRDR_IMAGE:{image_id}", source_image_id=image_id, old_split="source_partition_from_filename")

    # Class-folder copies of known APTOS/EyePACS IDs are joined to the original
    # label first. A folder/source disagreement remains visible and is excluded.
    archive1_root = root / "archive (1)" / "Dataset"
    for image in images_under(archive1_root):
        observed = grade_from_folder(image.parent.name)
        if observed is None:
            continue
        canonical_source, canonical_grade, canonical_group, subject = source_match(image.stem, aptos_labels, eye_labels)
        if canonical_source:
            grade = canonical_grade
            status = "verified_inherited_label" if canonical_grade == observed else "conflict"
            group = canonical_group
            label_source = f"{canonical_source} source label by image ID"
        else:
            grade, status, group, label_source = observed, "provisional_folder_label", f"ARCHIVE1_IMAGE:{normalize_id(image)}", "class folder"
        add(image, grade, "archive1_class_copy", status=status, label_source=label_source, group=group, subject_id=subject, observed_grade=observed, observed_grade_source="class folder", old_split="source_class_folder")

    # Two large mixed-source folders provide 236k candidates. Known IDs inherit
    # the original source grade where possible; unmatched numeric-folder labels
    # are kept as explicitly provisional candidates per the all-data request.
    archive_roots = [
        (root / "archive" / "augmented_resized_V2", "archive_augmented_resized_V2"),
        (root / "archive" / "dr_unified_v2", "archive_dr_unified_v2"),
    ]
    for archive_root, source in archive_roots:
        for image in images_under(archive_root):
            observed = grade_from_folder(image.parent.name)
            if observed is None:
                continue
            image_id = normalize_id(image)
            canonical_source, canonical_grade, canonical_group, subject = source_match(image_id, aptos_labels, eye_labels)
            if canonical_source:
                grade = canonical_grade
                status = "verified_inherited_label" if canonical_grade == observed else "conflict"
                group = canonical_group
                label_source = f"{canonical_source} source label by image ID"
            else:
                grade, status, group, label_source = observed, "provisional_folder_label", f"ARCHIVE_STEM:{image_id}", "numeric class folder; source lineage unresolved"
            add(image, grade, source, status=status, label_source=label_source, group=group, subject_id=subject, source_image_id=image_id, observed_grade=observed, observed_grade_source="numeric class folder", old_split=original_split(image))

    # Hash and decode every labeled candidate. Keep all candidate rows in the
    # audit CSV, including unreadable/conflicting records; only the final model
    # manifest filters them out.
    print(f"Joined {len(rows):,} labeled candidate rows. Hashing and decoding candidates...", flush=True)
    hash_rows: dict[str, list[int]] = defaultdict(list)
    unreadable_rows: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        image_path = Path(row["image_path"])
        try:
            payload = image_path.read_bytes()
            row["sha256"] = hashlib.sha256(payload).hexdigest()
            with Image.open(__import__("io").BytesIO(payload)) as image:
                image.verify()
            row["read_status"] = "readable"
            hash_rows[row["sha256"]].append(index)
        except Exception as exc:
            row["read_status"] = "unreadable"
            row["training_disposition"] = "exclude_unreadable"
            unreadable_rows.append({**row, "error": f"{type(exc).__name__}: {exc}"})
        if (index + 1) % 10000 == 0:
            print(f"  checked {index + 1:,}/{len(rows):,}", flush=True)

    exact_hash_conflicts: list[dict[str, str]] = []
    duplicate_summary: list[dict[str, str]] = []
    for digest, indexes in hash_rows.items():
        grades = {rows[index]["grade"] for index in indexes if rows[index]["label_status"] != "conflict"}
        if len(indexes) > 1:
            duplicate_summary.append({
                "sha256": digest,
                "rows": str(len(indexes)),
                "grades": ";".join(sorted(grades)),
                "sources": ";".join(sorted({rows[index]["source"] for index in indexes})),
                "canonical_path": min(rows[index]["image_path"] for index in indexes),
                "grade_conflict": str(len(grades) > 1).lower(),
            })
        if len(grades) > 1:
            for index in indexes:
                rows[index]["label_status"] = "exact_duplicate_label_conflict"
                rows[index]["training_disposition"] = "exclude_exact_hash_grade_conflict"
                exact_hash_conflicts.append(rows[index].copy())

    # Excluded source-label conflicts are also preserved, never silently fixed.
    for row in rows:
        if row["label_status"] == "conflict" and row["training_disposition"] == "candidate":
            row["training_disposition"] = "exclude_source_label_conflict"

    eligible_indices = [
        index for index, row in enumerate(rows)
        if row["read_status"] == "readable"
        and row["label_status"] not in {"conflict", "exact_duplicate_label_conflict"}
    ]
    uf = UnionFind(len(rows))
    key_owner: dict[str, int] = {}
    for index in eligible_indices:
        row = rows[index]
        keys = [f"identity:{row['identity_group_id']}", f"sha256:{row['sha256']}"]
        for key in keys:
            previous = key_owner.setdefault(key, index)
            uf.union(index, previous)
    components: dict[int, list[int]] = defaultdict(list)
    for index in eligible_indices:
        components[uf.find(index)].append(index)

    # Deterministic grouped stratification: all known same-patient/source-ID or
    # exact-hash aliases stay in one partition. Every candidate is retained in
    # candidate_manifest.csv; only source/hash conflicts and unreadable files
    # are excluded from the model manifest.
    rng = random.Random(args.seed)
    groups_by_grade: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for component, indexes in components.items():
        counts = Counter(int(rows[index]["grade"]) for index in indexes)
        modal_grade = counts.most_common(1)[0][0]
        groups_by_grade[modal_grade].append((component, indexes))
    component_split: dict[int, str] = {}
    for grade, groups in groups_by_grade.items():
        rng.shuffle(groups)
        groups.sort(key=lambda group: len(group[1]), reverse=True)
        target = {"train": 0.70 * sum(len(ix) for _, ix in groups), "val": 0.15 * sum(len(ix) for _, ix in groups), "test": 0.15 * sum(len(ix) for _, ix in groups)}
        seen = Counter()
        for component, indexes in groups:
            split = max(("train", "val", "test"), key=lambda name: target[name] - seen[name])
            component_split[component] = split
            seen[split] += len(indexes)
    for index in eligible_indices:
        component = uf.find(index)
        rows[index]["split"] = component_split[component]
        rows[index]["split_group_id"] = f"grp_{component:07d}"
        if len(hash_rows[rows[index]["sha256"]]) > 1:
            rows[index]["training_disposition"] = "include_exact_duplicate_alias"
        else:
            rows[index]["training_disposition"] = "include_candidate"

    training_rows = [rows[index] for index in eligible_indices]
    conflict_rows = [row for row in rows if row["training_disposition"].startswith("exclude_")]
    write_csv(output / "all_labeled_candidates.csv", rows, CANDIDATE_FIELDS)
    write_csv(output / "training_manifest.csv", training_rows, CANDIDATE_FIELDS)
    write_csv(output / "excluded_conflicts_and_unreadable.csv", conflict_rows, CANDIDATE_FIELDS)
    write_csv(output / "exact_duplicate_groups.csv", duplicate_summary, ["sha256", "rows", "grades", "sources", "canonical_path", "grade_conflict"])
    write_csv(output / "unreadable_images.csv", unreadable_rows, [*CANDIDATE_FIELDS, "error"])
    write_csv(output / "missing_labeled_images.csv", missing, ["source", "image_id", "reason"])

    source_counts = Counter(row["source"] for row in rows)
    training_source_counts = Counter(row["source"] for row in training_rows)
    split_counts = Counter(row["split"] for row in training_rows)
    grade_counts = Counter(row["grade"] for row in training_rows)
    status_counts = Counter(row["label_status"] for row in rows)
    duplicate_alias_rows = sum(1 for row in training_rows if row["training_disposition"] == "include_exact_duplicate_alias")
    cross_split_hashes = 0
    for indexes in hash_rows.values():
        splits = {rows[index]["split"] for index in indexes if rows[index]["split"]}
        cross_split_hashes += len(splits) > 1
    summary = {
        "dataset_root": str(root),
        "generated_by": Path(__file__).name,
        "seed": args.seed,
        "candidate_rows": len(rows),
        "training_manifest_rows": len(training_rows),
        "candidate_source_counts": dict(sorted(source_counts.items())),
        "training_source_counts": dict(sorted(training_source_counts.items())),
        "training_split_counts": dict(split_counts),
        "training_grade_counts": dict(sorted(Counter({int(k): v for k, v in grade_counts.items()}).items())),
        "label_status_counts": dict(sorted(status_counts.items())),
        "source_conflict_rows": sum(row["label_status"] == "conflict" for row in rows),
        "exact_duplicate_label_conflict_rows": len(exact_hash_conflicts),
        "unreadable_rows": len(unreadable_rows),
        "missing_labeled_images": len(missing),
        "same_grade_exact_duplicate_alias_rows_retained": duplicate_alias_rows,
        "exact_duplicate_groups": len(duplicate_summary),
        "exact_hash_groups_crossing_splits": cross_split_hashes,
        "provisional_labels_included": sum(row["label_status"].startswith("provisional") for row in training_rows),
        "important_limits": [
            "This is an exploratory all-candidate manifest. Provisional folder/source labels are included by request and may be wrong.",
            "Same-grade exact duplicate aliases are retained to use the full image-candidate pool, but are grouped into a single split and can overweight those image families.",
            "Near-duplicate transformed images have not been audited by perceptual hash.",
            "APTOS has no patient IDs; other source groupings are based on known ID conventions where available.",
            "Unlabeled images, segmentation masks, non-retinal data, and explicit label conflicts are not training rows.",
            "This split is internal and mixed-source, not independent external validation.",
        ],
        "outputs": {
            "candidate_manifest": str(output / "all_labeled_candidates.csv"),
            "training_manifest": str(output / "training_manifest.csv"),
            "excluded": str(output / "excluded_conflicts_and_unreadable.csv"),
            "duplicate_groups": str(output / "exact_duplicate_groups.csv"),
        },
    }
    (output / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
