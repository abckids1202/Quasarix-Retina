"""Measure hash-induced component sizes without changing the Phase 2 split."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq

from prepare_retina_phase2 import UnionFind
from retina_hash_index import cluster_fast


def summarize(uf, rows):
    members = defaultdict(list)
    for i in range(len(rows)):
        members[uf.find(i)].append(i)
    largest = max(members.values(), key=len)
    return {
        "component_count": len(members),
        "largest_component_rows": len(largest),
        "largest_component_fraction": len(largest) / len(rows),
        "largest_component_grades": dict(sorted(Counter(str(rows[i]["label"]) for i in largest).items())),
        "largest_component_sources": dict(sorted(Counter(rows[i]["source_dataset"] for i in largest).items())),
        "largest_component_sizes": sorted(map(len, members.values()), reverse=True)[:20],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    rows = pq.read_table(args.directory / "phase2_split_manifest.parquet").to_pylist()
    cache = pq.read_table(args.directory / "image_hashes.parquet").to_pylist()
    hashes = {row["image_id"]: row for row in cache}
    if not rows or len(hashes) != len(cache) or set(hashes) != {r["image_id"] for r in rows}:
        raise ValueError("Split and hash cache image IDs do not match.")
    if any(hashes[r["image_id"]]["sha256"] != r["sha256"] for r in rows):
        raise ValueError("Split and hash cache SHA-256 values do not match.")
    results = {"rows": len(rows), "method": "Independent radius-5 components for each hash type across all eight orientations."}
    for field in ("phash_variants", "dhash_variants"):
        print(f"Diagnosing {field}", flush=True)
        uf = UnionFind(len(rows))
        stats = cluster_fast([hashes[r["image_id"]][field] for r in rows], uf, progress=False)
        results[field] = {**summarize(uf, rows), "search_stats": stats}
    destination = args.directory / "gate2_group_diagnostics.json"
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
