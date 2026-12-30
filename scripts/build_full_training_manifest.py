"""Build a grouped, auditable manifest from the all-candidate inventory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


class Groups:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = bytearray(size)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fields: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def fingerprint(path: str, expected_sha: str) -> tuple[str, bytes]:
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("file changed after inventory")
    with Image.open(io.BytesIO(payload)) as image:
        image.draft("L", (64, 64))
        gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    low = dctn(pixels, norm="ortho")[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    value = sum(int(bit) << i for i, bit in enumerate(bits))
    thumb = gray.resize((16, 16), Image.Resampling.LANCZOS).tobytes()
    return f"{value:016x}", thumb


def similarity(a: bytes, b: bytes) -> float:
    # Compare the center, where the fundus is, to reduce the influence of black borders.
    x = np.frombuffer(a, dtype=np.uint8).reshape(16, 16)[2:14, 2:14].astype(np.float32).ravel()
    y = np.frombuffer(b, dtype=np.uint8).reshape(16, 16)[2:14, 2:14].astype(np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1000 else 0.0


def trusted(row: dict[str, str]) -> bool:
    return row["label_status"] in {"verified_source_label", "verified_inherited_label"} or (
        row["label_status"] == "provisional_source_label" and row["source"] in {"Moredataset1", "MMRDR_CFP"}
    )


def quality(row: dict[str, str]) -> float:
    if row["label_status"] == "verified_source_label":
        return 1.0
    if row["label_status"] == "verified_inherited_label":
        return 0.9
    if trusted(row):
        return 0.85
    return 0.5 if row["label_status"] == "provisional_source_label" else 0.25


def link_moredataset2(rows: list[dict[str, str]], root: Path) -> list[dict[str, str]]:
    """Recover renamed APTOS copies using their original IDs and image content."""
    originals = {Path(r["image_path"]).stem.casefold(): r for r in rows if r["source"] == "APTOS_2019"}
    rows = [r for r in rows if r["source"] != "Moredataset2"]
    # The last two folder names have inconsistent disease names. Their numeric
    # suffixes are checked against the original APTOS annotation.
    folders = {"no_dr": 0, "mild1": 1, "moderate2": 2, "severe4": 4, "proliferative3": 3}
    folder = root / "Moredataset2" / "aptos_sorted"
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            continue
        image_id = re.sub(r"_\d+$", "", path.stem.casefold())
        original = originals.get(image_id)
        observed = folders.get(path.parent.name.casefold())
        if original is None or observed is None:
            raise ValueError(f"Cannot link Moredataset2 image to an APTOS ID and grade folder: {path}")
        payload = path.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        matches = sha == original["sha256"]
        if not matches:
            try:
                a_hash, a_thumb = fingerprint(str(path), sha)
                b_hash, b_thumb = fingerprint(original["image_path"], original["sha256"])
                matches = (int(a_hash, 16) ^ int(b_hash, 16)).bit_count() <= 4 and similarity(a_thumb, b_thumb) >= 0.985
            except Exception:
                matches = False
        valid = matches and str(observed) == original["grade"] and original["label_status"] != "exact_duplicate_label_conflict"
        row = dict.fromkeys(rows[0].keys(), "")
        row.update({"image_path": str(path.resolve()), "grade": original["grade"], "source": "Moredataset2",
                    "label_status": "verified_inherited_label" if valid else "conflict",
                    "label_source": "APTOS train.csv by renamed ID and image match", "observed_grade": str(observed),
                    "observed_grade_source": "class folder numeric suffix; use APTOS annotation for grade", "original_split": "source_copy", "source_image_id": image_id,
                    "identity_group_id": f"APTOS_IMAGE:{image_id}", "sha256": sha, "read_status": "readable"})
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fingerprint-workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "full_manifest_summary.json").exists():
        raise FileExistsError("A completed manifest already exists. Use a new --output directory.")
    rows = read_csv(args.candidates)
    baseline = read_csv(args.baseline_manifest)
    if not rows or not baseline:
        raise ValueError("Candidate and baseline manifests must contain rows.")
    required = {"image_path", "grade", "source", "label_status", "identity_group_id", "sha256", "read_status"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Candidate manifest missing {sorted(required - rows[0].keys())}")
    rows = link_moredataset2(rows, args.dataset_root)

    # Fingerprints are cached by file content so an interrupted scan can resume.
    db = sqlite3.connect(args.output / "fingerprints.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS fingerprints (sha TEXT PRIMARY KEY, phash TEXT, thumb BLOB, error TEXT)")
    cache = {sha: (phash, thumb, error) for sha, phash, thumb, error in db.execute("SELECT sha, phash, thumb, error FROM fingerprints")}
    representatives: dict[str, int] = {}
    print(f"Reading {len(rows):,} candidate rows and fingerprinting unique files...", flush=True)
    for index, row in enumerate(rows):
        sha = row["sha256"]
        if row["read_status"] == "readable" and sha:
            representatives.setdefault(sha, index)

    def fingerprint_entry(item):
        sha, index = item
        try:
            phash, thumb = fingerprint(rows[index]["image_path"], sha)
            return sha, (phash, thumb, "")
        except Exception as exc:
            return sha, (None, None, f"{type(exc).__name__}: {exc}")

    pending = [(sha, index) for sha, index in representatives.items() if sha not in cache]
    if args.fingerprint_workers < 1:
        raise ValueError("Fingerprint workers must be positive.")
    with ThreadPoolExecutor(max_workers=args.fingerprint_workers) as pool:
        for offset in range(0, len(pending), 500):
            for sha, entry in pool.map(fingerprint_entry, pending[offset:offset + 500]):
                db.execute("INSERT OR REPLACE INTO fingerprints VALUES (?, ?, ?, ?)", (sha, *entry))
                cache[sha] = entry
            db.commit()
            print_progress = (offset + 500) % 10000 == 0 or offset + 500 >= len(pending)
            if print_progress:
                print(f"  fingerprinted {min(offset + 500, len(pending)):,}/{len(pending):,} new unique files", flush=True)
    db.commit()
    db.close()

    visual = Groups(len(rows))
    split_groups = Groups(len(rows))
    identities: dict[str, int] = {}
    for i, row in enumerate(rows):
        sha = row["sha256"]
        if sha in representatives:
            visual.join(i, representatives[sha])
            split_groups.join(i, representatives[sha])
        identity = row["identity_group_id"]
        if identity:
            split_groups.join(i, identities.setdefault(identity, i))
            # EyePACS patient IDs can contain two eyes with different grades.
            visual_id = ("EYE_IMAGE:" + row.get("source_image_id", "").casefold()
                         if identity.startswith("EYEPACS_PATIENT:") else identity)
            if visual_id and visual_id != "EYE_IMAGE:":
                other = identities.setdefault("visual:" + visual_id, i)
                visual.join(i, other)
                split_groups.join(i, other)

    # Five hash bands find all pairs at Hamming distance <= 4 unless a band
    # is excessively common. Correlation provides a second, conservative filter.
    bands = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    buckets = [defaultdict(list) for _ in bands]
    fingerprints: dict[int, tuple[int, bytes]] = {}
    edges = 0
    skipped_bands = 0
    edge_path = args.output / "near_duplicate_links.csv"
    with edge_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256_a", "sha256_b", "hamming", "center_correlation"])
        for position, (sha, i) in enumerate(representatives.items(), 1):
            phash, thumb, error = cache[sha]
            if error or phash is None or thumb is None:
                continue
            value = int(phash, 16)
            possible = set()
            keys = [(value >> offset) & ((1 << width) - 1) for offset, width in bands]
            for bucket, key in zip(buckets, keys):
                matches = bucket[key]
                if len(matches) <= 2000:
                    possible.update(matches)
                else:
                    skipped_bands += 1
            for j in possible:
                if visual.find(i) == visual.find(j):
                    continue
                other_hash, other_thumb = fingerprints[j]
                distance = (value ^ other_hash).bit_count()
                if distance > 4:
                    continue
                score = similarity(thumb, other_thumb)
                if score >= 0.985:
                    visual.join(i, j)
                    split_groups.join(i, j)
                    edges += 1
                    writer.writerow([sha, rows[j]["sha256"], distance, f"{score:.6f}"])
            fingerprints[i] = (value, thumb)
            for bucket, key in zip(buckets, keys):
                bucket[key].append(i)
            if position % 10000 == 0:
                print(f"  compared {position:,}/{len(representatives):,} unique files", flush=True)
    print(f"Linked {edges:,} additional near-duplicate pairs.", flush=True)

    # Preserve the baseline validation and test families as fixed comparison sets.
    baseline_paths = {r["image_path"].casefold(): r["split"] for r in baseline if r["split"] in {"val", "test"}}
    baseline_hashes = {}
    for row in baseline:
        if row["split"] in {"val", "test"} and row.get("image_sha256"):
            sha = row["image_sha256"]
            if baseline_hashes.get(sha) != "test":
                baseline_hashes[sha] = row["split"]

    def anchor(row):
        path_split = baseline_paths.get(row["image_path"].casefold())
        hash_split = baseline_hashes.get(row["sha256"])
        if "test" in (path_split, hash_split):
            return "test"
        return path_split or hash_split or ""

    visual_members = defaultdict(list)
    split_members = defaultdict(list)
    eligible = set()
    for i, row in enumerate(rows):
        row["candidate_split"] = row.get("split", "")
        row["split"] = ""
        row["sample_weight"] = ""
        row["visual_group_id"] = str(visual.find(i))
        row["training_disposition"] = "pending"
        visual_members[visual.find(i)].append(i)
        split_members[split_groups.find(i)].append(i)
        sha = row["sha256"]
        if row["read_status"] != "readable" or sha not in cache or cache[sha][2]:
            row["training_disposition"] = "exclude_unreadable_or_changed"
        elif row["label_status"] in {"conflict", "exact_duplicate_label_conflict"}:
            row["training_disposition"] = "exclude_source_or_exact_label_conflict"
        else:
            eligible.add(i)

    # Compare grades within image families, keeping a source annotation over a
    # conflicting folder label. Conflicting source annotations need review.
    for indexes in visual_members.values():
        active = [i for i in indexes if i in eligible]
        ambiguous_original = any(
            rows[i]["source"] in {"APTOS_2019", "EyePACS"}
            and rows[i]["label_status"] in {"conflict", "exact_duplicate_label_conflict"}
            for i in indexes
        )
        source_grades = {rows[i]["grade"] for i in active if trusted(rows[i])}
        grades = {rows[i]["grade"] for i in active}
        if ambiguous_original or len(source_grades) > 1 or (not source_grades and len(grades) > 1):
            rejected = active
        elif len(source_grades) == 1:
            rejected = [i for i in active if rows[i]["grade"] not in source_grades]
        else:
            rejected = []
        for i in rejected:
            eligible.remove(i)
            rows[i]["training_disposition"] = "exclude_image_family_grade_conflict"

    def preference(i):
        row = rows[i]
        original = row["source"] in {"APTOS_2019", "EyePACS", "Moredataset1", "MMRDR_CFP"}
        return (-int(original), -quality(row), row["source"], row["image_path"].casefold())

    assignments = {}
    strata = defaultdict(list)
    for group, indexes in split_members.items():
        anchors = {anchor(rows[i]) for i in indexes} - {""}
        active = [i for i in indexes if i in eligible]
        if "test" in anchors:
            assignments[group] = "test"
        elif "val" in anchors:
            assignments[group] = "val"
        else:
            candidates = [i for i in active if trusted(rows[i])]
            if not candidates:
                assignments[group] = "train"
            else:
                representative = min(candidates, key=preference)
                row = rows[representative]
                strata[(row["source"], row["grade"])].append(group)

    # Stratify new groups by source and grade. Small strata remain in training.
    rng = random.Random(args.seed)
    for groups in strata.values():
        groups.sort(key=lambda g: min(rows[i]["sha256"] or rows[i]["image_path"] for i in split_members[g]))
        rng.shuffle(groups)
        n = len(groups)
        n_test = int(n * 0.10) if n >= 10 else 0
        n_val = int(n * 0.10) if n >= 10 else 0
        for position, group in enumerate(groups):
            assignments[group] = "test" if position < n_test else "val" if position < n_test + n_val else "train"

    selected = []
    for group, indexes in split_members.items():
        split = assignments[group]
        stable_key = min(rows[i]["sha256"] or rows[i]["image_path"] for i in indexes)
        group_id = "group_" + hashlib.sha256(stable_key.encode()).hexdigest()[:20]
        for i in indexes:
            rows[i]["split_group_id"] = group_id
        active = [i for i in indexes if i in eligible]
        # In validation and test, score one trusted image per visual family.
        # Preserve the exact baseline holdout rows for the fixed comparison.
        locked = any(anchor(rows[i]) == split for i in indexes) if split != "train" else False
        chosen = {}
        for i in sorted(active, key=preference):
            row = rows[i]
            if split != "train" and (not trusted(row) or (locked and anchor(row) != split)):
                row["training_disposition"] = "exclude_from_evaluation_untrusted_or_linked"
                continue
            key = row["sha256"] if split == "train" else str(visual.find(i))
            if key in chosen:
                row["training_disposition"] = "exclude_duplicate_representation"
                continue
            chosen[key] = i
            row["split"] = split
            row["training_disposition"] = "include_" + split
            selected.append(i)

    train_counts = Counter(rows[i]["split_group_id"] for i in selected if rows[i]["split"] == "train")
    raw_weights = {}
    for i in selected:
        row = rows[i]
        if row["split"] == "train":
            raw_weights[i] = quality(row) / train_counts[row["split_group_id"]]
        else:
            row["sample_weight"] = "1"
    average = sum(raw_weights.values()) / len(raw_weights) if raw_weights else 0
    if not average:
        raise ValueError("No training rows survived the audit.")
    for i, weight in raw_weights.items():
        rows[i]["sample_weight"] = f"{weight / average:.8f}"

    selected_rows = [rows[i] for i in selected]
    split_counts = Counter(row["split"] for row in selected_rows)
    if any(not split_counts[split] for split in ("train", "val", "test")):
        raise ValueError(f"An output split is empty: {split_counts}")
    for split in ("train", "val", "test"):
        if {int(row["grade"]) for row in selected_rows if row["split"] == split} != set(range(5)):
            raise ValueError(f"{split} does not contain all five grades.")
    for field in ("split_group_id", "sha256", "visual_group_id"):
        seen = {}
        for row in selected_rows:
            previous = seen.setdefault(row[field], row["split"])
            if previous != row["split"]:
                raise ValueError(f"A {field} crosses splits.")

    fields = list(rows[0])
    write_csv(args.output / "full_candidate_audit.csv", rows, fields)
    write_csv(args.output / "full_training_manifest.csv", selected_rows, fields)
    summary = {
        "seed": args.seed,
        "candidate_rows": len(rows),
        "selected_rows": len(selected_rows),
        "split_counts": dict(split_counts),
        "split_grade_counts": {s: dict(Counter(r["grade"] for r in selected_rows if r["split"] == s)) for s in ("train", "val", "test")},
        "split_source_counts": {s: dict(Counter(r["source"] for r in selected_rows if r["split"] == s)) for s in ("train", "val", "test")},
        "dispositions": dict(Counter(r["training_disposition"] for r in rows)),
        "near_duplicate_links": edges,
        "skipped_overfull_hash_bands": skipped_bands,
        "fingerprint_errors": sum(bool(entry[2]) for entry in cache.values()),
        "baseline_test_rows_retained": sum(baseline_paths.get(r["image_path"].casefold()) == "test" and r["split"] == "test" for r in selected_rows),
        "limits": [
            "Perceptual matching is conservative and can miss crops, rotations and other transformations.",
            "Folder-only and unresolved source labels are used for training with reduced weights; evaluation requires source labels.",
            "The previous test has been inspected and is a comparison set, not an independent final benchmark.",
            "Patient IDs are unavailable for some sources, including APTOS.",
        ],
    }
    (args.output / "full_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

