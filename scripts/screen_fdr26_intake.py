"""Screen FDR26 against the frozen D1 sources without evaluating the test set.

All near-hash matches are quarantined conservatively. A hash match is a
candidate for review, not proof of duplication. The output is research-only.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from audit_new_retina_sources import digest, spreadsheet_rows
from prepare_retina_phase2 import hash_gray


def hashes(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        return hash_gray(gray)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--verification", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new output directory.")
    verification = json.loads(a.verification.read_text(encoding="utf-8"))
    vc = verification["counts"]
    if (vc.get("identical_local") != 3000 or vc.get("different_local_bytes", 0)
            or vc.get("missing_local_name", 0) or vc.get("extra_local_names", 0)):
        raise ValueError("Local FDR images do not all match the official release.")
    if digest(a.root / "metadata_classification_DR.xlsx", "md5") != "128b725a17177d38e419993c423ad4b9":
        raise ValueError("FDR metadata checksum differs.")
    meta = spreadsheet_rows(a.root / "metadata_classification_DR.xlsx")
    labels = {}
    expected_names = ["DR0 - Pas de RD", "DR1 - Minime", "DR2 - Moderee", "DR3 - Severe", "DR4 - Proliferante"]
    for row in meta:
        label = row["classe"]
        if label not in set("01234") or row["grade_DR"] != expected_names[int(label)]:
            raise ValueError("FDR grade fields disagree.")
        if row["image_id"] in labels:
            raise ValueError("Duplicate FDR metadata key.")
        labels[row["image_id"]] = label
    groups = defaultdict(list)
    for path in sorted((a.root / "Fundus_FDR26/images").glob("*.jpg")):
        if path.stem in labels:
            groups[digest(path)].append((path, labels[path.stem]))
    excluded = Counter()
    candidates = []
    for h, group in sorted(groups.items()):
        if len({label for _, label in group}) > 1:
            excluded["conflicting_exact_hash_groups"] += 1
        else:
            candidates.append((group[0][0], group[0][1], h))
            excluded["duplicate_extra_rows"] += len(group) - 1
    excluded["unmatched_metadata"] = len(set(labels) - {
        x.stem for x in (a.root / "Fundus_FDR26/images").glob("*.jpg")})

    with (a.d1 / "data/phase6_manifest.csv").open(encoding="utf-8", newline="") as f:
        d1 = list(csv.DictReader(f))
    if Counter(r["split"] for r in d1) != {"train": 56676, "val": 6616, "test": 6615}:
        raise ValueError("Unexpected frozen D1 split.")
    old_index = pq.read_table(ROOT / "artifacts/audits/retina-phase2-20261216-validated/image_hashes.parquet",
                              columns=["image_id", "sha256", "phash_variants"]).to_pylist()
    old = {r["image_id"]: r for r in old_index}
    ref_hashes, ref_ph = set(), []
    extra = []
    for row in d1:
        stem = Path(row["relative_path"]).stem
        if stem in old:
            ref_hashes.add(old[stem]["sha256"])
            ref_ph.append(old[stem]["phash_variants"][0])
        elif row["source_dataset"] in ("DDR_official_train", "DeepDRiD_regular_train"):
            extra.append(row)
        else:
            raise ValueError("D1 source missing from original hash index.")
    # DDR cache names encode the raw SHA. DeepDRiD names encode the raw stem.
    needed_ddr = {Path(r["relative_path"]).stem.removeprefix("ddr_") for r in extra
                  if r["source_dataset"] == "DDR_official_train"}
    ddr_root = a.root / "DDR-extracted-full/DDR-dataset/DR_grading/train"
    if not ddr_root.is_dir():
        raise FileNotFoundError(ddr_root)
    for path in ddr_root.glob("*.jpg"):
        h = digest(path)
        if h in needed_ddr:
            ref_hashes.add(h)
            ref_ph.append(hashes(path)[0])
            needed_ddr.remove(h)
    deep_root = a.root / "DeepDRiD-1.1/DeepDRiD-1.1/regular_fundus_images/regular-fundus-training/Images"
    deep_files = {p.stem: p for p in deep_root.rglob("*.jpg")}
    for row in extra:
        if row["source_dataset"] == "DeepDRiD_regular_train":
            key = Path(row["relative_path"]).stem.removeprefix("deepdrid_")
            path = deep_files[key]
            ref_hashes.add(digest(path))
            ref_ph.append(hashes(path)[0])
    if needed_ddr or len(ref_ph) != len(d1):
        raise ValueError("Incomplete raw D1 reference coverage.")
    print(f"Reference coverage: {len(ref_ph):,} D1 rows. Hashing {len(candidates):,} FDR candidates.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        ph = list(pool.map(hashes, (x[0] for x in candidates)))
    reference = np.asarray(ref_ph, dtype=np.uint64)
    originals = np.asarray([v[0] for v in ph], dtype=np.uint64)
    status = ["candidate"] * len(candidates)
    for i, ((_, _, h), variants) in enumerate(zip(candidates, ph)):
        if h in ref_hashes:
            status[i] = "exact_d1_overlap"
        elif any(np.any(np.bitwise_count(reference ^ np.uint64(v)) <= 4) for v in variants):
            status[i] = "possible_d1_overlap"
        # Exclude both ends of any within-FDR near-hash match.
        for v in variants:
            hits = np.flatnonzero(np.bitwise_count(originals ^ np.uint64(v)) <= 4)
            for j in hits:
                if j != i:
                    if status[i] == "candidate":
                        status[i] = "possible_within_fdr"
                    if status[j] == "candidate":
                        status[j] = "possible_within_fdr"
    a.output.mkdir(parents=True)
    with (a.output / "screened_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["raw_path", "label", "sha256", "screen_status"])
        for (path, label, h), state in zip(candidates, status):
            writer.writerow([str(path), label, h, state])
    report = {"status_counts": dict(Counter(status)), "candidate_grades": dict(Counter(
        row[1] for row, state in zip(candidates, status) if state == "candidate")),
        "excluded": dict(excluded), "d1_reference_rows": len(ref_ph),
        "d1_manifest_sha256": digest(a.d1 / "data/phase6_manifest.csv"),
        "metadata_sha256": digest(a.root / "metadata_classification_DR.xlsx"),
        "verification_sha256": digest(a.verification),
        "screened_candidates_sha256": digest(a.output / "screened_candidates.csv"),
        "screen": "pHash <=4, eight orientations vs original reference; conservative exclusion",
        "limitations": "No verified FDR patient IDs; FDR candidates may be used only in training for a research trial. "
                       "Hash screening cannot establish patient independence or rule out all transformed duplicates. "
                       "ALFEDIAM to ICDR mapping is provisional."}
    (a.output / "screen_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
