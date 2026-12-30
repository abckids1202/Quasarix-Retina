"""Retry Phase 2 using strict hash candidates and pixel-verified duplicate edges.

Reads the previous Phase 2 cache. Never modifies source images or the previous run.
"""

import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter

from prepare_retina_phase2 import (FRACTIONS, SPLITS, UnionFind, component_ids,
                                  sha256_file, stratified_groups)

HASH_RADIUS = 2
SIZE = 128
SSIM_MIN = 0.97
RMSE_MAX = 0.06
ASPECT_TOL = 0.02
ROTATED_SCALE_TOL = 0.10
SPLIT_TOL = 0.02
MAX_GROUP_FRACTION = 0.01


def inverse_orientation(orientation):
    turns, flipped = divmod(orientation, 2)
    return orientation if flipped else 2 * ((-turns) % 4)


def orient(array, orientation):
    turns, flipped = divmod(orientation, 2)
    result = np.rot90(array, turns)
    return np.fliplr(result) if flipped else result


def strict_candidates(hashes):
    """Find all <=2 matches between original anchors and oriented views.

    With three disjoint blocks, at least one block is identical for distance <=2.
    Search both directions and normalize orientations to the smaller row index.
    """
    pairs = defaultdict(set)
    # Use pHash independently. dHash's biased distribution generated millions
    # of weak candidates in the previous run.
    for field in ("phash_variants",):
        originals = [int(row[field][0]) for row in hashes]
        blocks = ((0, 22), (22, 21), (43, 21))
        indexes = [defaultdict(list) for _ in blocks]
        for i, value in enumerate(originals):
            for index, (offset, width) in zip(indexes, blocks):
                index[(value >> offset) & ((1 << width) - 1)].append(i)
        for j, row in enumerate(hashes):
            for orientation, raw in enumerate(row[field]):
                value = int(raw)
                candidates = set()
                for index, (offset, width) in zip(indexes, blocks):
                    candidates.update(index.get((value >> offset) & ((1 << width) - 1), ()))
                for i in candidates:
                    if i == j or (value ^ originals[i]).bit_count() > HASH_RADIUS:
                        continue
                    if i < j:
                        pairs[(i, j)].add(orientation)
                    else:
                        pairs[(j, i)].add(inverse_orientation(orientation))
        print(f"Candidate search complete for {field}; {len(pairs):,} pairs so far.", flush=True)
    return pairs


def crop_fundus(image):
    gray = np.asarray(image.convert("L"))
    mask = gray > 12
    ys = np.flatnonzero(mask.sum(axis=1) >= max(2, int(gray.shape[1] * 0.01)))
    xs = np.flatnonzero(mask.sum(axis=0) >= max(2, int(gray.shape[0] * 0.01)))
    if not len(xs) or not len(ys):
        raise ValueError("Image has no detectable fundus region.")
    return image.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))


def similarity(a, b):
    """Local 7x7 SSIM and normalized RMSE inside the fundus ellipse."""
    a, b = a.astype(np.float32) / 255, b.astype(np.float32) / 255
    ma, mb = uniform_filter(a, 7), uniform_filter(b, 7)
    va = np.maximum(uniform_filter(a * a, 7) - ma * ma, 0)
    vb = np.maximum(uniform_filter(b * b, 7) - mb * mb, 0)
    cov = uniform_filter(a * b, 7) - ma * mb
    score = ((2 * ma * mb + 0.01 ** 2) * (2 * cov + 0.03 ** 2) /
             ((ma * ma + mb * mb + 0.01 ** 2) * (va + vb + 0.03 ** 2)))
    yy, xx = np.ogrid[:SIZE, :SIZE]
    mask = ((xx - (SIZE - 1) / 2) / (SIZE * 0.42)) ** 2 + ((yy - (SIZE - 1) / 2) / (SIZE * 0.42)) ** 2 <= 1
    return float(score[mask].mean()), float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


def dimensions_match(a, b, orientation):
    aw, ah = a
    bw, bh = b
    if (orientation // 2) % 2:
        bw, bh = bh, bw
    aspect_error = abs((aw / ah) / (bw / bh) - 1)
    if aspect_error > ASPECT_TOL:
        return False
    if orientation:
        return max(aw / bw, bw / aw, ah / bh, bh / ah) <= 1 + ROTATED_SCALE_TOL
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new directory.")
    args.output.mkdir(parents=True)
    rows = sorted(pq.read_table(args.previous / "phase2_split_manifest.parquet").to_pylist(), key=lambda r: r["image_id"])
    cache = {r["image_id"]: r for r in pq.read_table(args.previous / "image_hashes.parquet").to_pylist()}
    ids = [r["image_id"] for r in rows]
    if not rows or len(set(ids)) != len(rows) or set(ids) != set(cache):
        raise ValueError("Manifest and hash cache IDs differ or are not unique.")
    hashes = [cache[i] for i in ids]
    for row, h in zip(rows, hashes):
        if not row["provenance_verified"] or row["label"] not in range(5) or row["sha256"] != h["sha256"]:
            raise ValueError(f"Invalid provenance, grade, or hash for {row['image_id']}")
        if any(len(h[field]) != 8 for field in ("phash_variants", "dhash_variants")):
            raise ValueError("Expected eight cached orientations.")
    pairs = strict_candidates(hashes)
    duplicate_uf = UnionFind(len(rows))
    edges = []
    verified_files = set()

    def checked_bytes(i):
        payload = Path(rows[i]["raw_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != rows[i]["sha256"]:
            raise ValueError(f"Source SHA-256 changed for {ids[i]}")
        verified_files.add(i)
        return payload

    for field in ("sha256",):
        first = {}
        for i, row in enumerate(rows):
            value = row.get(field)
            if value:
                if value in first:
                    if first[value] not in verified_files:
                        checked_bytes(first[value])
                    if i not in verified_files:
                        checked_bytes(i)
                    duplicate_uf.union(first[value], i)
                    if field == "sha256":
                        edges.append({"a": ids[first[value]], "b": ids[i], "method": "sha256", "orientation": 0, "ssim": None, "rmse": None})
                else:
                    first[value] = i

    @lru_cache(maxsize=8192)
    def thumbnail(i):
        payload = checked_bytes(i)
        with Image.open(io.BytesIO(payload)) as image:
            image = ImageOps.exif_transpose(image).convert("L")
            dimensions = image.size
            cropped = crop_fundus(image)
            thumb = np.asarray(cropped.resize((SIZE, SIZE), Image.Resampling.LANCZOS))
        return dimensions, thumb

    stats = Counter()
    print(f"Verifying {len(pairs):,} strict candidate pairs.", flush=True)
    for position, ((i, j), orientations) in enumerate(sorted(pairs.items()), 1):
        if rows[i]["sha256"] == rows[j]["sha256"]:
            stats["already_exact_sha256"] += 1
            continue
        da, a = thumbnail(i)
        db, b = thumbnail(j)
        accepted = None
        for orientation in sorted(orientations):
            if not dimensions_match(da, db, orientation):
                stats["orientation_dimension_rejections"] += 1
                continue
            ssim, rmse = similarity(a, orient(b, orientation))
            if ssim >= SSIM_MIN and rmse <= RMSE_MAX:
                accepted = (orientation, ssim, rmse)
                break
        if accepted:
            orientation, ssim, rmse = accepted
            duplicate_uf.union(i, j)
            edges.append({"a": ids[i], "b": ids[j], "method": "ssim_rmse", "orientation": orientation, "ssim": ssim, "rmse": rmse})
            stats["pixel_verified_pairs"] += 1
        else:
            stats["rejected_candidate_pairs"] += 1
        if position % 5000 == 0:
            print(f"  checked {position:,}/{len(pairs):,}", flush=True)

    duplicate_groups, duplicate_ids = component_ids(duplicate_uf, ids, "verified_")
    uf = UnionFind(len(rows))
    for indexes in duplicate_groups.values():
        for i in indexes[1:]:
            uf.union(indexes[0], i)
    for field in ("patient_id", "origin_group"):
        first = {}
        for i, row in enumerate(rows):
            value = row.get(field)
            if value:
                uf.union(first.setdefault(value, i), i)
    groups, group_ids = component_ids(uf, ids, "group_")
    by_id = {group_ids[indexes[0]]: indexes for indexes in groups.values()}
    grades = [r["label"] for r in rows]
    assignment, counts = stratified_groups(by_id, grades, args.seed)
    out = [{**r, "previous_phase2_split": r["split"], "previous_phase2_hash_cluster_id": r["hash_cluster_id"],
            "split": SPLITS[assignment[group_ids[i]]], "hash_cluster_id": duplicate_ids[i],
            "split_group_id": group_ids[i]} for i, r in enumerate(rows)]
    pq.write_table(pa.Table.from_pylist(out), args.output / "phase2_split_manifest.parquet", compression="zstd")
    edge_schema = pa.schema([("a", pa.string()), ("b", pa.string()), ("method", pa.string()), ("orientation", pa.int64()),
                             ("ssim", pa.float64()), ("rmse", pa.float64())])
    pq.write_table(pa.Table.from_pylist(edges, schema=edge_schema), args.output / "verified_duplicate_pairs.parquet", compression="zstd")
    sizes = sorted(map(len, groups.values()), reverse=True)
    total_grades = np.bincount(grades, minlength=5)
    fractions = counts.sum(axis=1) / len(rows)
    grade_fractions = counts / total_grades[None, :]
    reasons = []
    if sizes[0] / len(rows) > MAX_GROUP_FRACTION:
        reasons.append("Largest connected group exceeds 1% of rows.")
    if np.any(np.abs(fractions - np.array(FRACTIONS)) > SPLIT_TOL):
        reasons.append("Split sizes exceed the two-percentage-point tolerance.")
    if np.any(counts == 0) or np.any(np.abs(grade_fractions - np.array(FRACTIONS)[:, None]) > SPLIT_TOL):
        reasons.append("Grade allocation exceeds tolerance or a grade is absent.")
    report = {"status": "pending_disk_verification", "usable_for_phase3": False, "input_rows": len(rows),
              "input_manifest_sha256": sha256_file(args.previous / "phase2_split_manifest.parquet"),
              "input_hash_cache_sha256": sha256_file(args.previous / "image_hashes.parquet"), "seed": args.seed,
              "settings": {"hash_radius": HASH_RADIUS, "ssim_min": SSIM_MIN, "rmse_max": RMSE_MAX,
                           "thumbnail_size": SIZE, "aspect_tolerance": ASPECT_TOL, "rotated_scale_tolerance": ROTATED_SCALE_TOL,
                           "split_tolerance": SPLIT_TOL, "max_group_fraction": MAX_GROUP_FRACTION},
              "candidate_hash": "pHash only", "candidate_pairs": len(pairs), "verification_counts": dict(stats),
              "source_files_rechecked": len(verified_files), "verified_edge_rows": len(edges),
              "verified_duplicate_components": len(duplicate_groups),
              "verified_duplicate_rows_grouped": len(rows) - len(duplicate_groups),
              "verified_duplicate_components_with_grade_disagreement": sum(len({grades[i] for i in indexes}) > 1 for indexes in duplicate_groups.values()),
              "connected_group_count": len(groups), "largest_group_sizes": sizes[:20],
              "known_patient_rows": sum(bool(r.get("patient_id")) for r in rows),
              "unknown_patient_rows": sum(not r.get("patient_id") for r in rows),
              "split_rows": {s: int(counts[i].sum()) for i, s in enumerate(SPLITS)},
              "grade_counts_by_split": {s: {str(g): int(counts[i, g]) for g in range(5)} for i, s in enumerate(SPLITS)},
              "balance_failure_reasons": reasons,
              "limitations": ["Unknown patient IDs prevent a guarantee of patient independence.",
                              "Strict hash screening and pixel verification can miss transformed duplicates.",
                              "Verified similarity is heuristic and may require manual review."]}
    (args.output / "gate2_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("candidate_pairs", "verification_counts", "largest_group_sizes", "split_rows", "balance_failure_reasons")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
