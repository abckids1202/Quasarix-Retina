from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .input_validation import read_validated_image

MANIFEST_COLUMNS = ["image_path", "grade", "source", "split", "subject_id"]
VALID_SPLITS = {"unassigned", "train", "val", "test", "external"}


def _grade_int(value: object, source: str) -> int:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric != int(numeric) or int(numeric) not in range(5):
        raise ValueError(f"{source} grade must be an integer from 0 through 4; found {value!r}")
    return int(numeric)


def _resolve_image(images_dir: Path, image_id: object) -> Path:
    raw = str(image_id).strip()
    candidate = Path(raw)
    if candidate.suffix:
        paths = [images_dir / candidate.name]
    else:
        paths = [images_dir / f"{raw}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff")]
    for path in paths:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"No image file found for {raw!r} under {images_dir}")


def _csv_column(frame: pd.DataFrame, requested: str | None, candidates: Iterable[str], source: str) -> str:
    columns = {str(name).strip().casefold(): str(name) for name in frame.columns}
    if requested:
        actual = columns.get(requested.strip().casefold())
        if actual is None:
            raise ValueError(f"{source} CSV has no column {requested!r}; found {list(frame.columns)}")
        return actual
    for candidate in candidates:
        actual = columns.get(candidate.casefold())
        if actual is not None:
            return actual
    raise ValueError(f"Could not find a required column in {source} CSV. Found {list(frame.columns)}")


def _write_frame(rows: list[dict], output: str | Path) -> Path:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(target, index=False)
    return target


def prepare_aptos(labels_csv: str | Path, images_dir: str | Path, output: str | Path) -> Path:
    """Create a local manifest from the APTOS competition training labels."""
    labels_path, image_root = Path(labels_csv), Path(images_dir)
    frame = pd.read_csv(labels_path)
    image_column = _csv_column(frame, None, ("id_code", "image name", "image_name"), "APTOS")
    grade_column = _csv_column(frame, None, ("diagnosis", "grade", "retinopathy grade"), "APTOS")
    rows = []
    for _, record in frame.iterrows():
        grade = _grade_int(record[grade_column], "APTOS")
        rows.append({
            "image_path": str(_resolve_image(image_root, record[image_column])),
            "grade": grade,
            "source": "aptos",
            "split": "unassigned",
            "subject_id": "",
        })
    return _write_frame(rows, output)


def _idrid_rows(labels_csv: str | Path, images_dir: str | Path) -> list[dict]:
    frame = pd.read_csv(labels_csv)
    image_column = _csv_column(frame, None, ("image name", "image_name", "id_code"), "IDRiD")
    grade_column = _csv_column(frame, None, ("retinopathy grade", "grade", "diagnosis"), "IDRiD")
    rows = []
    for _, record in frame.iterrows():
        grade = _grade_int(record[grade_column], "IDRiD")
        rows.append({
            "image_path": str(_resolve_image(Path(images_dir), record[image_column])),
            "grade": grade,
            "source": "idrid",
            "split": "external",
            "subject_id": "",
        })
    return rows


def prepare_idrid(
    train_labels_csv: str | Path,
    train_images_dir: str | Path,
    test_labels_csv: str | Path,
    test_images_dir: str | Path,
    output: str | Path,
) -> Path:
    """Combine the published IDRiD grading partitions as untouched external data."""
    rows = _idrid_rows(train_labels_csv, train_images_dir)
    rows.extend(_idrid_rows(test_labels_csv, test_images_dir))
    paths = [row["image_path"] for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("IDRiD grading partitions contain repeated image paths")
    return _write_frame(rows, output)


def read_manifest(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    missing = set(MANIFEST_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Manifest is empty")
    frame = frame[MANIFEST_COLUMNS].copy()
    grades = pd.to_numeric(frame["grade"], errors="raise")
    if not np.isfinite(grades).all() or not (grades % 1 == 0).all() or not grades.isin(range(5)).all():
        raise ValueError("Every original grade must be an integer from 0 through 4")
    frame["grade"] = grades.astype(int)
    frame["source"] = frame["source"].astype(str).str.strip().str.lower()
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    if not frame["split"].isin(VALID_SPLITS).all():
        raise ValueError(f"Split values must be one of {sorted(VALID_SPLITS)}")
    frame["image_path"] = frame["image_path"].astype(str)
    if frame["image_path"].str.strip().eq("").any() or frame["source"].eq("").any():
        raise ValueError("Every manifest row needs a nonempty image_path and source")
    frame["subject_id"] = frame["subject_id"].fillna("").astype(str).str.strip()
    return frame


def split_source(
    manifest_path: str | Path,
    source: str,
    output: str | Path,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Path:
    if not 0.05 <= val_fraction <= 0.5:
        raise ValueError("val_fraction must be between 0.05 and 0.5")
    frame = read_manifest(manifest_path)
    selected = frame.index[(frame["source"] == source.lower()) & (frame["split"] == "unassigned")]
    if len(selected) < 10:
        raise ValueError(f"Need at least 10 unassigned rows for source {source!r}; found {len(selected)}")
    subset = frame.loc[selected]
    binary = (subset["grade"].to_numpy() >= 2).astype(int)
    if len(np.unique(binary)) != 2 or np.bincount(binary).min() < 2:
        raise ValueError("Both binary classes need at least two examples to create a stratified split")
    groups = subset["subject_id"].to_numpy(dtype=str)
    has_groups = np.any(groups != "")
    if has_groups:
        groups = np.asarray([value if value else f"__unidentified_row_{i}" for i, value in enumerate(groups)])
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_local, val_local = next(splitter.split(np.zeros(len(subset)), binary, groups))
        if len(np.unique(binary[train_local])) < 2 or len(np.unique(binary[val_local])) < 2:
            raise ValueError("The patient-group split did not leave both classes in train and validation")
    else:
        train_local, val_local = train_test_split(
            np.arange(len(subset)), test_size=val_fraction, random_state=seed, stratify=binary
        )
    frame.loc[subset.index[train_local], "split"] = "train"
    frame.loc[subset.index[val_local], "split"] = "val"
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def merge_manifests(paths: list[str | Path], output: str | Path) -> Path:
    if not paths:
        raise ValueError("At least one manifest is required")
    frames = [read_manifest(path) for path in paths]
    merged = pd.concat(frames, ignore_index=True)
    duplicate_paths = merged["image_path"].duplicated(keep=False)
    if duplicate_paths.any():
        repeated = merged.loc[duplicate_paths, "image_path"].tolist()[:5]
        raise ValueError(f"Manifests contain repeated image paths, for example: {repeated}")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(target, index=False)
    return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(manifest_path: str | Path) -> dict:
    frame = read_manifest(manifest_path)
    unreadable = []
    input_policy_rejections = []
    hashes: dict[str, list[dict]] = defaultdict(list)
    dimensions = []
    for record in frame.itertuples(index=False):
        path = Path(record.image_path)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
            dimensions.append({"width": width, "height": height})
            _, rejection = read_validated_image(path)
            if rejection:
                input_policy_rejections.append({"path": str(path), "reason": rejection})
            hashes[_sha256(path)].append({"path": str(path), "source": record.source, "split": record.split})
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError, ValueError) as error:
            unreadable.append({"path": str(path), "error": str(error)})

    duplicate_groups = [items for items in hashes.values() if len(items) > 1]
    cross_split_duplicates = [
        items for items in duplicate_groups if len({item["split"] for item in items}) > 1
    ]
    patient_split_groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in frame.itertuples(index=False):
        if record.subject_id:
            patient_split_groups[(record.source, record.subject_id)].add(record.split)
    patient_leaks = [
        {"source": source, "subject_id": subject_id, "splits": sorted(splits)}
        for (source, subject_id), splits in patient_split_groups.items()
        if len(splits) > 1
    ]
    counts = (
        frame.assign(binary_label=np.where(frame["grade"] >= 2, "grade_2_to_4", "grade_0_to_1"))
        .groupby(["source", "split", "grade", "binary_label"], dropna=False)
        .size().rename("count").reset_index().to_dict(orient="records")
    )
    report = {
        "manifest": str(Path(manifest_path).resolve()),
        "rows": int(len(frame)),
        "counts": counts,
        "patient_ids_available": bool(frame["subject_id"].ne("").any()),
        "unreadable_images": unreadable,
        "input_policy_rejections": input_policy_rejections,
        "exact_duplicate_groups": duplicate_groups,
        "cross_split_duplicates": cross_split_duplicates,
        "patient_split_leaks": patient_leaks,
        "image_width_height_min_max": {
            "width": [min((d["width"] for d in dimensions), default=None), max((d["width"] for d in dimensions), default=None)],
            "height": [min((d["height"] for d in dimensions), default=None), max((d["height"] for d in dimensions), default=None)],
        },
        "split_limitation": None if frame["subject_id"].ne("").all() else "At least one source lacks subject IDs; image-level split uncertainty may understate correlation.",
        "passed": not unreadable and not input_policy_rejections and not duplicate_groups and not patient_leaks,
    }
    return report


def save_json(data: dict, output: str | Path) -> Path:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return target
