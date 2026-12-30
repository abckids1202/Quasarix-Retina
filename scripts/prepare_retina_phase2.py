"""Hash verified retinal images, group linked records, and create a checked split.

No image preprocessing outputs or training jobs are created. All hash comparisons
are exact within the requested Hamming radius, across all eight orientations.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.fft import dctn
from retina_hash_index import cluster_fast

ORIENTATIONS = [f"rotate_{turns * 90}{'_flip' if flip else ''}" for turns in range(4) for flip in (False, True)]
SPLITS = ("train", "val", "test")
FRACTIONS = (0.8, 0.1, 0.1)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.merges = 0

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b] or (self.size[a] == self.size[b] and a > b):
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.merges += 1
        return True


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_hash(bits):
    return int.from_bytes(np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes(), "big")


def hash_gray(gray):
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    medium = np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
    phashes, dhashes = [], []
    for turns in range(4):
        for flip in (False, True):
            p = np.rot90(small, turns)
            d = np.rot90(medium, turns)
            if flip:
                p, d = np.fliplr(p), np.fliplr(d)
            low = dctn(p, norm="ortho")[:8, :8].ravel()[1:]
            phashes.append(pack_hash(np.concatenate(([False], low > np.median(low)))))
            dh = np.asarray(Image.fromarray(np.ascontiguousarray(d)).resize((9, 8), Image.Resampling.BILINEAR))
            dhashes.append(pack_hash((dh[:, 1:] > dh[:, :-1]).ravel()))
    return phashes, dhashes


def hash_image(row):
    path = Path(row["raw_path"])
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch for image_id={row['image_id']}")
    with Image.open(io.BytesIO(payload)) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        ph, dh = hash_gray(gray)
    return ph, dh


def patient_and_eye(row, mmr_laterality):
    origin = row["origin_group"]
    patient = row.get("patient_id") or None
    eye = None
    source = "manifest_metadata" if patient else "unknown"
    if origin.startswith("EyePACS:"):
        image_id = origin.split(":", 1)[1]
        match = re.fullmatch(r"(\d+)_(left|right)", image_id, flags=re.I)
        if match:
            derived = f"EyePACS:{match.group(1)}"
            if patient and patient != derived:
                raise ValueError(f"Conflicting patient IDs for image_id={row['image_id']}")
            patient, eye, source = derived, match.group(2).lower(), "eyepacs_source_image_id"
    elif origin.startswith("MMRDR_CFP:"):
        eye = mmr_laterality.get(origin.split(":", 1)[1].casefold())
    return patient, eye, source


def load_mmr_laterality(path):
    if path is None:
        return {}
    mapping, conflicts = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = Path(row["image"]).stem.casefold()
            eye = {"0": "left", "1": "right"}.get(row["lr"])
            if key in mapping and mapping[key] != eye:
                conflicts.add(key)
            mapping[key] = eye
    for key in conflicts:
        mapping.pop(key, None)
    return mapping


class HammingIndex:
    """Exact radius-5 search using three blocks and radius 1 per block.

    If the total distance is <=5, at least one of three blocks has distance
    <=1. Every candidate is checked using the complete 64-bit hash.
    """

    def __init__(self):
        self.blocks = ((0, 22), (22, 21), (43, 21))
        self.buckets = [defaultdict(list) for _ in self.blocks]
        self.owners = {}
        self.neighbor_pairs = 0
        self.repeated_hashes = 0

    def add(self, value, owner, on_match):
        if value in self.owners:
            previous = self.owners[value]
            if previous != owner:
                self.repeated_hashes += 1
                on_match(previous, owner)
            return
        candidates = set()
        keys = []
        for bucket, (offset, width) in zip(self.buckets, self.blocks):
            key = (value >> offset) & ((1 << width) - 1)
            keys.append(key)
            candidates.update(bucket.get(key, ()))
            for bit in range(width):
                candidates.update(bucket.get(key ^ (1 << bit), ()))
        for other in candidates:
            previous = self.owners[other]
            if previous != owner and (value ^ other).bit_count() <= 5:
                self.neighbor_pairs += 1
                on_match(previous, owner)
        self.owners[value] = owner
        for bucket, key in zip(self.buckets, keys):
            bucket[key].append(value)


def cluster_hashes(hashes, uf):
    index = HammingIndex()
    for image_index, variants in enumerate(hashes):
        for value in dict.fromkeys(variants):
            index.add(value, image_index, uf.union)
        if (image_index + 1) % 10000 == 0:
            print(f"  indexed {image_index + 1:,} images", flush=True)
    return {"unique_hash_values": len(index.owners), "repeated_hash_associations": index.repeated_hashes,
            "neighboring_hash_value_pairs": index.neighbor_pairs}


def component_ids(uf, image_ids, prefix):
    members = defaultdict(list)
    for i in range(len(image_ids)):
        members[uf.find(i)].append(i)
    labels = [None] * len(image_ids)
    for indexes in members.values():
        smallest = min(image_ids[i] for i in indexes)
        group_id = prefix + hashlib.sha256(smallest.encode()).hexdigest()[:24]
        for i in indexes:
            labels[i] = group_id
    return members, labels


def stratified_groups(groups, grades, seed):
    totals = np.bincount(grades, minlength=5).astype(np.float64)
    if np.any(totals == 0):
        raise ValueError("All five grades must be present in the input.")
    n = float(totals.sum())
    fractions = np.array(FRACTIONS)
    targets = fractions[:, None] * totals[None, :]
    actual = np.zeros((3, 5), dtype=np.float64)
    group_counts = {key: np.bincount([grades[i] for i in indexes], minlength=5).astype(np.float64)
                    for key, indexes in groups.items()}
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda key: (float(np.max(group_counts[key] / totals)), len(groups[key])), reverse=True)

    def cost_delta(split, change):
        before = actual[split] - targets[split]
        grade_delta = np.sum((2 * before * change + change * change) / (fractions[split] * totals * totals))
        size_before = actual[split].sum() - fractions[split] * n
        size_change = change.sum()
        return float(grade_delta + 0.5 * (2 * size_before * size_change + size_change ** 2) / (fractions[split] * n ** 2))

    assignment = {}
    for key in order:
        counts = group_counts[key]
        split = min(range(3), key=lambda s: (cost_delta(s, counts), s))
        assignment[key] = split
        actual[split] += counts
    for _ in range(5):
        moved = 0
        rng.shuffle(order)
        for key in order:
            old, counts = assignment[key], group_counts[key]
            if actual[old].sum() <= counts.sum() or np.any((actual[old] > 0) & (actual[old] - counts <= 0)):
                continue
            best, gain = old, 0.0
            remove_cost = cost_delta(old, -counts)
            for new in range(3):
                if new == old:
                    continue
                delta = remove_cost + cost_delta(new, counts)
                if delta < gain - 1e-14:
                    best, gain = new, delta
            if best != old:
                actual[old] -= counts
                actual[best] += counts
                assignment[key] = best
                moved += 1
        if not moved:
            break
    return assignment, actual.astype(int)


def verify_hash_separation(hashes, splits):
    """Re-index hashes using split owners and count cross-split radius matches."""
    overlaps = Counter()
    for variants in hashes:
        index = HammingIndex()
        for i, values in enumerate(variants):
            for value in dict.fromkeys(values):
                def check(a, b):
                    if splits[a] != splits[b]:
                        overlaps["cross_split_hash_links"] += 1
                index.add(value, i, check)
    return overlaps["cross_split_hash_links"]


def run(args):
    manifest_hash = sha256_file(args.manifest)
    table = pq.read_table(args.manifest)
    records = sorted(table.to_pylist(), key=lambda r: r["image_id"])
    if not records or any(not r["provenance_verified"] or r["label"] not in range(5) for r in records):
        raise ValueError("Input must contain only verified canonical grades 0-4.")
    image_ids = [r["image_id"] for r in records]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Input image_id values are not unique.")
    laterality = load_mmr_laterality(args.mmr_annotations)
    patients, eyes, patient_sources = zip(*(patient_and_eye(r, laterality) for r in records))
    if args.hash_cache:
        cached = pq.read_table(args.hash_cache).to_pylist()
        cache_by_id = {r["image_id"]: r for r in cached}
        if len(cached) != len(records) or len(cache_by_id) != len(records):
            raise ValueError("Hash cache row count or image IDs differ from the manifest.")
        hashes = []
        for row in records:
            item = cache_by_id.get(row["image_id"], {})
            if item.get("sha256") != row["sha256"] or any(len(item.get(k, [])) != 8 for k in ("phash_variants", "dhash_variants")):
                raise ValueError(f"Hash cache mismatch for image_id={row['image_id']}")
            hashes.append((item["phash_variants"], item["dhash_variants"]))
        shutil.copyfile(args.hash_cache, args.output / "image_hashes.parquet")
        print(f"Reusing {len(records):,} previously SHA-256-checked hash records.", flush=True)
    else:
        print(f"Hashing {len(records):,} verified images with {args.workers} workers.", flush=True)
        hashes = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0, len(records), 512):
                hashes.extend(pool.map(hash_image, records[offset:offset + 512]))
                if len(hashes) % 5000 < 512 or len(hashes) == len(records):
                    print(f"  hashed {len(hashes):,}/{len(records):,}", flush=True)
        hash_table = pa.table({"image_id": image_ids, "sha256": [r["sha256"] for r in records],
                               "phash_variants": pa.array([h[0] for h in hashes], type=pa.list_(pa.uint64())),
                               "dhash_variants": pa.array([h[1] for h in hashes], type=pa.list_(pa.uint64()))})
        pq.write_table(hash_table, args.output / "image_hashes.parquet", compression="zstd")

    hash_uf = UnionFind(len(records))
    print("Clustering pHash variants.", flush=True)
    ph_stats = cluster_fast([h[0] for h in hashes], hash_uf)
    print("Clustering dHash variants.", flush=True)
    dh_stats = cluster_fast([h[1] for h in hashes], hash_uf)
    hash_members, hash_ids = component_ids(hash_uf, image_ids, "hash_")
    group_uf = UnionFind(len(records))
    for indexes in hash_members.values():
        for i in indexes[1:]:
            group_uf.union(indexes[0], i)
    hash_group_merges = group_uf.merges
    for values in (patients, [r["origin_group"] for r in records]):
        first = {}
        for i, value in enumerate(values):
            if value:
                group_uf.union(first.setdefault(value, i), i)
    groups, group_ids = component_ids(group_uf, image_ids, "group_")
    grades = [r["label"] for r in records]
    # Use stable component IDs as keys for deterministic assignment.
    groups_by_id = {group_ids[indexes[0]]: indexes for indexes in groups.values()}
    assignment, _ = stratified_groups(groups_by_id, grades, args.seed)
    split_names = [SPLITS[assignment[group]] for group in group_ids]

    patient_splits, hash_splits, group_splits, origin_splits = (defaultdict(set) for _ in range(4))
    counts = {split: Counter() for split in SPLITS}
    for i, split in enumerate(split_names):
        if patients[i]:
            patient_splits[patients[i]].add(split)
        hash_splits[hash_ids[i]].add(split)
        group_splits[group_ids[i]].add(split)
        if records[i]["origin_group"]:
            origin_splits[records[i]["origin_group"]].add(split)
        counts[split][str(grades[i])] += 1
    cross = {"patient_ids": sum(len(s) > 1 for s in patient_splits.values()),
             "hash_clusters": sum(len(s) > 1 for s in hash_splits.values()),
             "connected_groups": sum(len(s) > 1 for s in group_splits.values()),
             "origin_groups": sum(len(s) > 1 for s in origin_splits.values())}
    print("Checking assigned splits against the computed hash components.", flush=True)
    cross["hash_links"] = sum(len({split_names[i] for i in indexes}) > 1 for indexes in hash_members.values())
    grade_coverage = all(set(counts[s]) == {"0", "1", "2", "3", "4"} for s in SPLITS)
    hash_conflicts = sum(len({grades[i] for i in indexes}) > 1 for indexes in hash_members.values() if len(indexes) > 1)
    sizes = sorted((len(indexes) for indexes in groups.values()), reverse=True)
    passed = not any(cross.values()) and grade_coverage
    # A component larger than the largest target split makes 80/10/10 impossible.
    # Save the structurally valid proposal for diagnosis; the disk validator
    # must reject it for Phase 3 if this necessary bound fails.
    balance = {"largest_group_rows": sizes[0], "largest_group_fraction": sizes[0] / len(records),
               "largest_target_fraction": max(FRACTIONS),
               "target_ruled_out_by_largest_group": sizes[0] > max(FRACTIONS) * len(records)}
    report = {"status": "pending_disk_verification" if passed else "failed", "input_rows": len(records), "manifest_sha256": manifest_hash,
              "balance_assessment": balance, "usable_for_phase3": False,
              "seed": args.seed, "target_fractions": dict(zip(SPLITS, FRACTIONS)),
              "actual_split_rows": {s: sum(counts[s].values()) for s in SPLITS},
              "grade_counts_by_split": {s: {str(g): counts[s][str(g)] for g in range(5)} for s in SPLITS},
              "actual_split_fractions": {s: sum(counts[s].values()) / len(records) for s in SPLITS},
              "cross_split_overlap": cross, "all_grades_in_each_split": grade_coverage,
              "hash_cluster_count": len(hash_members), "multi_image_hash_clusters": sum(len(x) > 1 for x in hash_members.values()),
              "hash_cluster_rows_collapsed": hash_uf.merges, "hash_clusters_with_grade_disagreement": hash_conflicts,
              "connected_group_count": len(groups), "connected_group_rows_collapsed": group_uf.merges,
              "additional_merges_from_patient_and_origin": group_uf.merges - hash_group_merges,
              "largest_connected_group_sizes": sizes[:20], "known_patient_rows": sum(bool(x) for x in patients),
              "unknown_patient_rows": sum(not x for x in patients), "known_laterality_rows": sum(bool(x) for x in eyes),
              "phash": ph_stats, "dhash": dh_stats, "orientations": ORIENTATIONS, "hamming_threshold": 5,
              "hash_cache_reused": str(args.hash_cache.resolve()) if args.hash_cache else None,
              "method": "64-bit DCT pHash and horizontal dHash; all 8 orientations compared within each hash type. Group by known patient, annotated origin, and hash links.",
              "limitations": ["Unknown patient IDs prevent a guarantee of patient independence.",
                              "Perceptual hashes can miss transformed copies or connect unrelated images. Grade disagreement in a hash cluster requires review.",
                              "This is a new internal split of previously used data, not an independent external test.",
                              "Hash link counts are unique value-pair checks, not all image-pair combinations."]}
    if passed:
        out = []
        for i, row in enumerate(records):
            out.append({**row, "prior_split": row.get("split"), "split": split_names[i], "patient_id": patients[i],
                        "patient_id_evidence": patient_sources[i], "eye": eyes[i], "hash_cluster_id": hash_ids[i],
                        "split_group_id": group_ids[i]})
        pq.write_table(pa.Table.from_pylist(out), args.output / "phase2_split_manifest.parquet", compression="zstd")
    (args.output / "gate2_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "actual_split_rows", "grade_counts_by_split", "cross_split_overlap",
                                              "hash_cluster_rows_collapsed", "connected_group_count", "unknown_patient_rows")}, indent=2), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mmr-annotations", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hash-cache", type=Path, help="Reuse a SHA-256-checked Phase 2 hash cache with matching image IDs and hashes.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Use a new output directory and a positive worker count.")
    args.output.mkdir(parents=True)
    try:
        passed = run(args)
    except Exception as exc:
        (args.output / "gate2_validation.json").write_text(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf-8")
        raise
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
