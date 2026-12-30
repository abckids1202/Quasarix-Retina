"""Compare inherited candidates with their annotated originals before label transfer.

Uses source-ID links or prior perceptual candidates, then checks image alignment
at 96 pixels in eight orientations. A match remains heuristic evidence.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from resolve_retina_provenance import load_labels, normalized_id, valid_grade


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    root = args.root
    aptos, _ = load_labels(root / "aptos2019-blindness-detection/train.csv", "id_code", "diagnosis")
    eyes, _ = load_labels(root / "archive (3)/trainLabels.csv", "image", "level")
    mmr, _ = load_labels(root / "Moredataset4/ResearchFILES/RetinK DR Dataset/MMRDR-CFP/RetinKANNOT.csv", "image", "grade")
    direct = {"APTOS_2019": aptos, "EyePACS": eyes, "MMRDR_CFP": mmr}
    anchors_hash, anchors_id = {}, {}
    for row in rows(args.prepared / "full_candidate_audit.csv"):
        source = row["source"]
        if source not in direct or row["read_status"] != "readable":
            continue
        image_id = normalized_id(row["source_image_id"] or row["image_path"])
        grade = valid_grade(row["grade"])
        if grade is None or direct[source].get(image_id) != grade:
            continue
        if source != "MMRDR_CFP" and row["label_status"] != "verified_source_label":
            continue
        anchor = (source, image_id, grade, row["sha256"], row["image_path"])
        anchors_hash[row["sha256"]] = anchor
        anchors_id[(source, image_id)] = anchor
    edges = defaultdict(set)
    for row in rows(args.evidence / "transform_check/transform_candidates.csv"):
        if row["candidate_type"] not in {"resize_candidate", "aligned_near_copy_candidate", "rotation_or_flip_candidate"}:
            continue
        a, b = row["sha256_a"], row["sha256_b"]
        if a in anchors_hash and b not in anchors_hash:
            edges[b].add(anchors_hash[a])
        if b in anchors_hash and a not in anchors_hash:
            edges[a].add(anchors_hash[b])
    tasks = []
    for row in rows(args.prepared / "full_training_manifest.csv"):
        sha, grade = row["sha256"], valid_grade(row["grade"])
        if sha in anchors_hash or grade is None:
            continue
        refs = set(edges.get(sha, ()))
        group = row.get("identity_group_id", "")
        source = "APTOS_2019" if group.startswith("APTOS_IMAGE:") else "EyePACS" if group.startswith("EYEPACS_PATIENT:") else ""
        image_id = normalized_id(row["source_image_id"] or row["image_path"])
        if row["label_status"] == "verified_inherited_label" and (source, image_id) in anchors_id:
            refs.add(anchors_id[(source, image_id)])
        if refs:
            tasks.append((sha, row["image_path"], row["source"], grade, sorted(refs)))

    grid = np.indices((96, 96), dtype=np.float32)
    mask = (grid[0] - 47.5) ** 2 + (grid[1] - 47.5) ** 2 < 39 ** 2

    @lru_cache(maxsize=20000)
    def thumb(path):
        try:
            with Image.open(path) as image:
                image.draft("RGB", (192, 192))
                image = ImageOps.exif_transpose(image).convert("L").resize((96, 96), Image.Resampling.LANCZOS)
                return np.asarray(image, dtype=np.uint8).copy()
        except (OSError, ValueError):
            return None

    def unit(image):
        values = image[mask].astype(np.float32)
        values -= values.mean()
        norm = float(np.sqrt(np.sum(values * values)))
        return values / norm if norm >= 8 * len(values) ** 0.5 else None

    def check(task):
        sha, path, source, grade, refs = task
        image = thumb(path)
        best = None
        passing_grades = set()
        if image is not None:
            for ref in refs:
                original = thumb(ref[4])
                if original is None:
                    continue
                target = unit(original)
                if target is None:
                    continue
                for turns in range(4):
                    for flip in (False, True):
                        oriented = np.rot90(image, turns)
                        if flip:
                            oriented = np.fliplr(oriented)
                        values = unit(oriented)
                        if values is None:
                            continue
                        score = float(np.sum(target * values))
                        if score >= 0.998:
                            passing_grades.add(ref[2])
                        if best is None or score > best[0]:
                            best = (score, ref, f"rotate_{turns * 90}" + ("_flip" if flip else ""))
        if best is None:
            return [sha, source, grade, "", "", "", "", "", "", False, "unreadable_or_low_variance"]
        score, ref, transform = best
        passed = score >= 0.998 and passing_grades == {grade} and ref[2] == grade
        reason = "matched_annotation_and_image" if passed else "grade_conflict" if passing_grades and passing_grades != {grade} else "image_match_below_threshold"
        return [sha, source, grade, ref[0], ref[1], ref[3], ref[2], f"{score:.6f}", transform, passed, reason]

    totals, by_source = Counter(), defaultdict(Counter)
    with (args.output / "lineage_matches.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_sha256", "source", "observed_grade", "reference_source", "reference_image_id",
                         "reference_sha256", "reference_grade", "correlation", "transform", "passed", "reason"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, result in enumerate(pool.map(check, tasks), 1):
                writer.writerow(result)
                totals[result[-1]] += 1
                by_source[result[1]][result[-1]] += 1
                if n % 10000 == 0:
                    print(f"Compared {n:,}/{len(tasks):,} candidates", flush=True)
    report = {"candidates_checked": len(tasks), "outcomes": dict(totals),
              "by_source": {s: dict(c) for s, c in sorted(by_source.items())},
              "threshold": 0.998, "method": "96px central-circle grayscale correlation across 8 orientations; source ID or prior visual link required.",
              "limitations": "Image matching is heuristic and can miss crops and arbitrary rotations; it does not validate clinical labels independently."}
    (args.output / "lineage_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
