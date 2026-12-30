"""Audit cross-source DDR/MMRDR overlap in the pinned train/validation manifest.

Read-only. Never opens a test row, changes labels, or treats a hash match as proof.
Hashes and similarity are calculated on the standardized cache, not original images.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
from PIL import Image
from scipy.fft import dctn
import retina_binary as b
from retry_retina_phase2 import orient, crop_fundus, similarity

PIN = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"
DDR, MMRDR = "DDR_official_train", "MMRDR_CFP"

def phash(gray):
    values = dctn(gray.astype(np.float32), type=2, norm="ortho")[:8,:8].ravel()
    bits = values > np.median(values[1:])
    bits[0] = False
    return sum(int(bit) << i for i, bit in enumerate(bits))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifests", "cache", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Preserve prior audit outputs.")
    record, train, val = b.load_rows(a)
    if record["train_val_sha256"] != PIN:
        raise ValueError("Unexpected manifest.")
    rows = [r for r in train+val if r["source_dataset"] in (DDR, MMRDR)]
    ddr = [r for r in rows if r["source_dataset"] == DDR]
    mm = [r for r in rows if r["source_dataset"] == MMRDR]
    if not ddr or not mm:
        raise ValueError("Missing expected source.")
    root = a.cache.resolve()
    def path(r):
        rel = Path(r["relative_path"])
        result = (root / rel).resolve()
        if rel.is_absolute() or not result.is_relative_to(root):
            raise ValueError("Unsafe cache path.")
        return result
    @lru_cache(maxsize=256)
    def small(rel):
        with Image.open(root / rel) as im:
            return np.array(crop_fundus(im.convert("L")).resize((128,128), Image.Resampling.BILINEAR))
    def hash_row(r, variants):
        file = path(r)
        if b.d1.sha(file) != r["sha256"]:
            raise ValueError("Cache checksum mismatch.")
        with Image.open(file) as im:
            gray = np.array(crop_fundus(im.convert("L")).resize((32,32), Image.Resampling.BILINEAR))
        return [phash(orient(gray, i)) for i in range(8 if variants else 1)]
    # Three disjoint blocks guarantee a candidate for Hamming distance <= 2.
    blocks = ((0,22),(22,21),(43,21))
    indexes = [defaultdict(list) for _ in blocks]
    hashes = []
    for i,r in enumerate(ddr):
        h = hash_row(r,False)[0]
        hashes.append(h)
        for index,(offset,width) in zip(indexes,blocks):
            index[(h >> offset) & ((1 << width)-1)].append(i)
    print(f"Indexed {len(ddr):,} DDR rows.", flush=True)
    exact = defaultdict(list)
    for i,r in enumerate(ddr):
        exact[r["sha256"]].append(i)
    a.output.mkdir(parents=True)
    counts = Counter()
    disagreements = Counter()
    import csv
    with (a.output / "verified_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ddr_row_fingerprint","mmrdr_row_fingerprint","ddr_split","mmrdr_split",
                         "ddr_grade","mmrdr_grade","orientation","ssim","rmse","exact_cache_sha"])
        def fingerprint(r):
            return hashlib.sha256(r["relative_path"].encode()).hexdigest()
        for j,r in enumerate(mm):
            hs = hash_row(r,True)
            candidates = defaultdict(set)
            for orientation,h in enumerate(hs):
                ids = set()
                for index,(offset,width) in zip(indexes,blocks):
                    ids.update(index.get((h >> offset) & ((1 << width)-1),()))
                for i in ids:
                    if (h ^ hashes[i]).bit_count() <= 2:
                        candidates[i].add(orientation)
            for i in exact.get(r["sha256"],()):
                candidates[i].add(0)
            for i, orientations in candidates.items():
                d = ddr[i]
                counts["hash_candidate_pairs"] += 1
                is_exact = d["sha256"] == r["sha256"]
                best = None
                for orientation in sorted(orientations):
                    ssim,rmse = similarity(small(d["relative_path"]), orient(small(r["relative_path"]),orientation))
                    if best is None or ssim > best[0]:
                        best = (ssim,rmse,orientation)
                ssim,rmse,orientation = best
                if not is_exact and not (ssim >= .97 and rmse <= .06):
                    counts["rejected_pixel_pairs"] += 1
                    continue
                counts["verified_pairs"] += 1
                counts["exact_cache_pairs"] += int(is_exact)
                counts["cross_split_pairs"] += int(d["split"] != r["split"])
                counts["grade_disagreement_pairs"] += int(d["grade"] != r["grade"])
                counts["binary_disagreement_pairs"] += int(d["label"] != r["label"])
                if d["grade"] in ("1","2") or r["grade"] in ("1","2"):
                    counts["grade_1_or_2_involved_pairs"] += 1
                    if d["grade"] != r["grade"]:
                        disagreements[d["grade"]+" vs "+r["grade"]] += 1
                writer.writerow([fingerprint(d),fingerprint(r),d["split"],r["split"],d["grade"],r["grade"],
                                 orientation,round(ssim,6),round(rmse,6),is_exact])
            if (j+1)%2000 == 0:
                print(f"Checked {j+1:,}/{len(mm):,} MMRDR rows.", flush=True)
    summary = {"manifest_sha256": PIN, "scope": "train/val only; standardized cache",
        "source_counts": {DDR: len(ddr), MMRDR: len(mm)},
        "grade_counts": [{"source":s,"split":t,"grade":g,"n":n} for (s,t,g),n in
            sorted(Counter((r["source_dataset"],r["split"],r["grade"]) for r in rows).items())],
        "pair_counts": dict(counts), "grade_1_2_disagreement_pairs": dict(disagreements),
        "method": "64-bit pHash <=2, 8 orientations, cropped grayscale SSIM >=0.97 and RMSE <=0.06 or exact cache SHA",
        "limitations": ["Heuristic matching can miss re-registered or differently cropped shared images.",
            "Pixel similarity is not clinical label adjudication. No labels changed.",
            "DDR has no development rows in this manifest; patient identity and original raw lineage remain incomplete.",
            "Counts are pairs, not unique patients or images. Locked test was not opened."],
        "test_evaluated": False}
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(dict(counts),indent=2))

if __name__ == "__main__":
    main()
