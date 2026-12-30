"""Standardize a passed Phase 2 manifest with resumable local output.

Source images are read-only. Run with the project Python on Windows.
"""

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFilter, ImageOps

SIZE = 512
QUALITY = 92
METHOD = "fundus-crop-local-contrast-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def standardize(payload):
    with Image.open(io.BytesIO(payload)) as source:
        source.draft("RGB", (1024, 1024))
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_size = image.size
        small = image.convert("L")
        small.thumbnail((512, 512), Image.Resampling.BILINEAR)
        mask = np.asarray(small) > 12
        ys = np.flatnonzero(mask.sum(axis=1) >= max(2, int(mask.shape[1] * .01)))
        xs = np.flatnonzero(mask.sum(axis=0) >= max(2, int(mask.shape[0] * .01)))
        if not len(xs) or not len(ys):
            # Preserve a decodable near-black source without enhancing noise.
            # The quality flag makes it available for separate review.
            return ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=(0, 0, 0)), original_size, "no_detectable_fundus"
        w, h = image.size
        sw, sh = small.size
        box = (int(xs[0] * w / sw), int(ys[0] * h / sh),
               min(w, int(np.ceil((xs[-1] + 1) * w / sw))), min(h, int(np.ceil((ys[-1] + 1) * h / sh))))
        image = ImageOps.pad(image.crop(box), (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
        blur = image.filter(ImageFilter.GaussianBlur(radius=12))
        rgb = np.asarray(image, dtype=np.float32)
        low = np.asarray(blur, dtype=np.float32)
        foreground = np.asarray(image.convert("L")) > 10
        adjusted = np.clip(1.5 * rgb - .5 * low + 64, 0, 255).astype(np.uint8)
        adjusted[~foreground] = 0
        return Image.fromarray(adjusted), original_size, "standardized"


def process_one(task):
    image_id, raw_path, expected_sha, destination = task
    try:
        payload = Path(raw_path).read_bytes()
        if digest(payload) != expected_sha:
            raise ValueError("Source SHA-256 mismatch")
        image, source_size, quality = standardize(payload)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=QUALITY, subsampling=0, optimize=False)
        output = buffer.getvalue()
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".jpg.tmp")
        temp.write_bytes(output)
        os.replace(temp, dest)
        return (image_id, destination, digest(output), len(output), source_size[0], source_size[1], None, quality)
    except Exception as exc:
        return (image_id, destination, None, 0, 0, 0, f"{type(exc).__name__}: {exc}", "failed")


def target_path(root, image_id):
    key = digest(image_id.encode("utf-8"))
    return str(root / "images" / key[:2] / (key + ".jpg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    if gate.get("status") != "passed" or not gate.get("usable_for_phase3"):
        raise ValueError("Phase 2 has not passed Gate 2.")
    root = args.image_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    config = {"manifest_sha256": file_digest(args.manifest), "gate_sha256": file_digest(args.gate),
              "image_root": str(root), "method": METHOD, "size": SIZE, "jpeg_quality": QUALITY}
    config_path = root / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing output belongs to a different run.")
    else:
        if any(root.iterdir()):
            raise ValueError("Image root must be empty or contain this run's configuration.")
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = pq.read_table(args.manifest).to_pylist()
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids) or len(rows) != gate["input_rows"]:
        raise ValueError("Manifest identity or count mismatch.")
    if any(r["split"] not in ("train", "val", "test") or r["label"] not in range(5) for r in rows):
        raise ValueError("Invalid split or grade.")
    db = sqlite3.connect(root / "progress.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, path TEXT, sha TEXT, bytes INTEGER, width INTEGER, height INTEGER, error TEXT)")
    if "quality" not in {r[1] for r in db.execute("PRAGMA table_info(results)")}:
        db.execute("ALTER TABLE results ADD COLUMN quality TEXT NOT NULL DEFAULT 'standardized'")
    completed = {r[0] for r in db.execute("SELECT id FROM results WHERE error IS NULL") if Path(target_path(root, r[0])).is_file()}
    tasks = [(r["image_id"], r["raw_path"], r["sha256"], target_path(root, r["image_id"])) for r in rows if r["image_id"] not in completed]
    started = time.perf_counter()
    count = 0

    def store(result):
        nonlocal count
        db.execute("INSERT OR REPLACE INTO results (id,path,sha,bytes,width,height,error,quality) VALUES (?,?,?,?,?,?,?,?)", result)
        count += 1
        if count % 100 == 0:
            db.commit()
        if count % 500 == 0:
            elapsed = time.perf_counter() - started
            print(f"Standardized {len(completed) + count:,}/{len(rows):,}; {count / elapsed:.1f} images/s", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # A representative pilot estimates disk use before the full output is created.
        pilot = random.Random(42).sample(tasks, min(128, len(tasks)))
        pilot_ids = {t[0] for t in pilot}
        pilot_results = list(pool.map(process_one, pilot, chunksize=4))
        for result in pilot_results:
            store(result)
        db.commit()
        valid_sizes = [r[3] for r in pilot_results if not r[6]]
        if valid_sizes:
            average = sum(valid_sizes) / len(valid_sizes)
            projected = int(average * len(rows))
            free = shutil.disk_usage(root).free
            print(f"Pilot mean {average / 1024:.1f} KiB; projected total {projected / 2**30:.2f} GiB; free {free / 2**30:.2f} GiB", flush=True)
            remaining = int(average * (len(rows) - len(completed) - len(valid_sizes)))
            if remaining > free * .9:
                raise RuntimeError("Insufficient free space for projected output.")
        remaining_tasks = (t for t in tasks if t[0] not in pilot_ids)
        for result in pool.map(process_one, remaining_tasks, chunksize=8):
            store(result)
    db.commit()
    results = {r[0]: r for r in db.execute("SELECT * FROM results")}
    errors = [{"image_id": i, "error": results[i][6] if i in results else "Missing result"}
              for i in ids if i not in results or results[i][6]]
    (args.report_dir / "phase3_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if errors:
        (args.report_dir / "phase3_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
        raise RuntimeError(f"{len(errors)} images failed. See phase3_errors.json; rerun to retry.")
    output_rows = []
    for row in rows:
        _, path, sha, size, width, height, _, quality = results[row["image_id"]]
        output_rows.append({**row, "standardized_path": path, "standardized_sha256": sha,
                            "standardized_bytes": size, "decoded_width": width, "decoded_height": height,
                            "quality_flag": quality})
    pq.write_table(pa.Table.from_pylist(output_rows), args.report_dir / "phase3_standardized_manifest.parquet", compression="zstd")
    summary = {**config, "status": "pending_output_verification", "rows": len(rows),
               "output_bytes": sum(r["standardized_bytes"] for r in output_rows),
               "quality_flags": {q: sum(r["quality_flag"] == q for r in output_rows) for q in sorted({r["quality_flag"] for r in output_rows})},
               "quality_policy": "Near-black images with no detectable fundus are padded without enhancement and flagged for review.",
               "elapsed_seconds_this_run": time.perf_counter() - started}
    (args.report_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    db.close()


if __name__ == "__main__":
    main()
