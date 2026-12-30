"""Independently reopen and validate a strict Phase 2 retry before Gate 2."""

import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq
from PIL import Image, ImageOps
import numpy as np

from prepare_retina_phase2 import FRACTIONS, SPLITS, UnionFind, sha256_file
from retry_retina_phase2 import (HASH_RADIUS, SIZE, SSIM_MIN, RMSE_MAX, ASPECT_TOL,
                                 ROTATED_SCALE_TOL, SPLIT_TOL, MAX_GROUP_FRACTION,
                                 crop_fundus, dimensions_match, inverse_orientation, orient, similarity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    path = args.directory / "gate2_validation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if sha256_file(args.previous / "phase2_split_manifest.parquet") != report["input_manifest_sha256"]:
        raise ValueError("Previous manifest changed.")
    if sha256_file(args.previous / "image_hashes.parquet") != report["input_hash_cache_sha256"]:
        raise ValueError("Previous hash cache changed.")
    original = {r["image_id"]: r for r in pq.read_table(args.previous / "phase2_split_manifest.parquet").to_pylist()}
    hashes = {r["image_id"]: r for r in pq.read_table(args.previous / "image_hashes.parquet").to_pylist()}
    rows = pq.read_table(args.directory / "phase2_split_manifest.parquet").to_pylist()
    edges = pq.read_table(args.directory / "verified_duplicate_pairs.parquet").to_pylist()
    ids = {r["image_id"]: i for i, r in enumerate(rows)}
    errors = Counter()
    if len(ids) != len(rows) or set(ids) != set(original) or set(ids) != set(hashes):
        raise ValueError("Row identities differ from the input.")
    dup = UnionFind(len(rows))
    groups = UnionFind(len(rows))
    counts = np.zeros((3, 5), dtype=np.int64)
    for i, r in enumerate(rows):
        old = original[r["image_id"]]
        for field in ("label", "sha256", "raw_path", "patient_id", "origin_group", "source_dataset", "provenance_verified"):
            if r.get(field) != old.get(field):
                errors["changed_" + field] += 1
        if r["split"] not in SPLITS or r["label"] not in range(5) or not r["provenance_verified"]:
            errors["invalid_row"] += 1
        else:
            counts[SPLITS.index(r["split"]), r["label"]] += 1
        if hashes[r["image_id"]]["sha256"] != r["sha256"]:
            errors["hash_cache_mismatch"] += 1

    @lru_cache(maxsize=8192)
    def checked_image(i):
        row = rows[i]
        payload = Path(row["raw_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Source SHA-256 changed for {row['image_id']}")
        with Image.open(io.BytesIO(payload)) as image:
            image = ImageOps.exif_transpose(image).convert("L")
            return image.size, np.asarray(crop_fundus(image).resize((SIZE, SIZE), Image.Resampling.LANCZOS))

    checked_edges = Counter()
    for edge in edges:
        if edge["a"] not in ids or edge["b"] not in ids or edge["a"] == edge["b"]:
            errors["invalid_edge"] += 1
            continue
        i, j = ids[edge["a"]], ids[edge["b"]]
        a, b = rows[i], rows[j]
        method = edge["method"]
        if method == "sha256":
            if a["sha256"] != b["sha256"]:
                errors["invalid_sha_edge"] += 1
        elif method == "ssim_rmse":
            o = edge["orientation"]
            if o not in range(8):
                errors["invalid_orientation"] += 1
                continue
            ha, hb = hashes[edge["a"]]["phash_variants"], hashes[edge["b"]]["phash_variants"]
            distance = min((ha[0] ^ hb[o]).bit_count(), (hb[0] ^ ha[inverse_orientation(o)]).bit_count())
            if distance > HASH_RADIUS:
                errors["invalid_hash_edge"] += 1
            da, ta = checked_image(i)
            db, tb = checked_image(j)
            if not dimensions_match(da, db, o):
                errors["invalid_dimensions"] += 1
            ssim, rmse = similarity(ta, orient(tb, o))
            if ssim < SSIM_MIN or rmse > RMSE_MAX or abs(ssim - edge["ssim"]) > 1e-6 or abs(rmse - edge["rmse"]) > 1e-6:
                errors["invalid_pixel_edge"] += 1
        else:
            errors["unknown_edge_method"] += 1
            continue
        checked_edges[method] += 1
        dup.union(i, j)

    # Reconstruct the expected partitions from evidence and known metadata.
    for field in ("sha256", "patient_id", "origin_group"):
        first = {}
        for i, row in enumerate(rows):
            value = row.get(field)
            if value:
                j = first.setdefault(value, i)
                if field == "sha256":
                    dup.union(j, i)
                else:
                    groups.union(j, i)
    for i in range(len(rows)):
        groups.union(i, dup.find(i))
    for uf, field in ((dup, "hash_cluster_id"), (groups, "split_group_id")):
        root_to_saved, saved_to_root, saved_split = {}, {}, {}
        for i, r in enumerate(rows):
            root, saved = uf.find(i), r[field]
            if root_to_saved.setdefault(root, saved) != saved or saved_to_root.setdefault(saved, root) != root:
                errors["partition_mismatch_" + field] += 1
            if saved_split.setdefault(saved, r["split"]) != r["split"]:
                errors["cross_split_" + field] += 1
    for field in ("patient_id", "origin_group"):
        seen = {}
        for r in rows:
            value = r.get(field)
            if value and seen.setdefault(value, r["split"]) != r["split"]:
                errors["cross_split_" + field] += 1
    overlap = {}
    for field in ("patient_id", "origin_group", "hash_cluster_id", "split_group_id"):
        memberships = defaultdict(set)
        for row in rows:
            if row.get(field):
                memberships[row[field]].add(row["split"])
        overlap[field] = sum(len(splits) > 1 for splits in memberships.values())
    largest = max(Counter(groups.find(i) for i in range(len(rows))).values())
    fractions = counts.sum(axis=1) / len(rows)
    totals = counts.sum(axis=0)
    reasons = []
    if errors:
        reasons.append("Partition or evidence verification failed.")
    if largest / len(rows) > MAX_GROUP_FRACTION:
        reasons.append("Largest group exceeds 1% of rows.")
    if np.any(np.abs(fractions - np.array(FRACTIONS)) > SPLIT_TOL):
        reasons.append("Split sizes exceed tolerance.")
    if np.any(totals == 0) or np.any(counts == 0) or np.any(np.abs(counts / np.maximum(totals, 1) - np.array(FRACTIONS)[:, None]) > SPLIT_TOL):
        reasons.append("Grade allocation exceeds tolerance or a grade is absent.")
    report["disk_verification"] = {"status": "passed" if not errors else "failed", "errors": dict(errors),
        "rows_reopened": len(rows), "edges_checked": dict(checked_edges), "cross_split_overlap": overlap,
        "largest_group_rows": largest,
        "largest_group_fraction": largest / len(rows),
        "split_rows": {s: int(counts[i].sum()) for i, s in enumerate(SPLITS)},
        "grade_counts_by_split": {s: {str(g): int(counts[i, g]) for g in range(5)} for i, s in enumerate(SPLITS)}}
    report["status"] = "failed" if reasons else "passed"
    report["usable_for_phase3"] = not reasons
    report["failure_reasons"] = reasons
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"status": report["status"], "disk_verification": report["disk_verification"], "failure_reasons": reasons}, indent=2), flush=True)
    if reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
