"""Check existing near-duplicate links for geometric transform evidence.

This is a heuristic check of previously linked pairs, not an exhaustive image search.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    paths, sources, hashes = {}, defaultdict(set), Counter()
    with args.audit.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sha = row["sha256"]
            if sha and row["read_status"] == "readable":
                paths.setdefault(sha, row["image_path"])
                sources[sha].add(row["source"])
                hashes[sha] += 1
    with args.links.open(encoding="utf-8-sig", newline="") as stream:
        links = list(csv.DictReader(stream))
    needed = sorted({row[key] for row in links for key in ("sha256_a", "sha256_b")})

    def thumbnail(sha):
        try:
            with Image.open(paths[sha]) as image:
                size = image.size
                image.draft("L", (96, 96))
                gray = ImageOps.exif_transpose(image).convert("L").resize((64, 64), Image.Resampling.BILINEAR)
            pixels = np.asarray(gray, dtype=np.float32)
            pixels = pixels - pixels.mean()
            norm = np.linalg.norm(pixels)
            return sha, (pixels / norm if norm > 0 else pixels, size)
        except (KeyError, OSError, ValueError):
            return sha, None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        thumbs = dict(pool.map(thumbnail, needed))
    counts, by_source, errors = Counter(), defaultdict(Counter), 0
    with (args.output / "transform_candidates.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sha256_a", "sha256_b", "candidate_type", "best_transform", "correlation", "identity_correlation", "sources_a", "sources_b"])
        for row in links:
            a, b = row["sha256_a"], row["sha256_b"]
            if thumbs.get(a) is None or thumbs.get(b) is None:
                errors += 1
                continue
            x, size_a = thumbs[a]
            y, size_b = thumbs[b]
            transforms = {"identity": y, "flip_horizontal": np.fliplr(y), "flip_vertical": np.flipud(y)}
            for turns in (1, 2, 3):
                transforms[f"rotate_{turns * 90}"] = np.rot90(y, turns)
                transforms[f"rotate_{turns * 90}_flip"] = np.fliplr(np.rot90(y, turns))
            scores = {name: float(np.sum(x * image)) for name, image in transforms.items()}
            best = max(scores, key=scores.get)
            score, identity = scores[best], scores["identity"]
            if score >= 0.995 and best != "identity" and score - identity >= 0.02:
                kind = "rotation_or_flip_candidate"
            elif identity >= 0.995 and size_a != size_b:
                kind = "resize_candidate"
            elif identity >= 0.995:
                kind = "aligned_near_copy_candidate"
            else:
                kind = "weak_or_unresolved"
            counts[kind] += 1
            for source in sources[a] | sources[b]:
                by_source[source][kind] += 1
            writer.writerow([a, b, kind, best, f"{score:.6f}", f"{identity:.6f}",
                             ";".join(sorted(sources[a])), ";".join(sorted(sources[b]))])
    report = {"linked_pairs_checked": sum(counts.values()), "unreadable_or_missing_pairs": errors,
              "pair_types": dict(counts), "by_source": {s: dict(c) for s, c in sorted(by_source.items())},
              "exact_hash_groups_with_multiple_rows": sum(n > 1 for n in hashes.values()),
              "method": "64x64 grayscale correlation, 8 orientations, threshold 0.995; only previously linked pairs.",
              "limitations": "Candidates are heuristic. The prior link search can miss rotated, cropped or otherwise transformed copies."}
    (args.output / "transform_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
