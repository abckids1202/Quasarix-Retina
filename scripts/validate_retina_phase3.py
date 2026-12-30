"""Verify every standardized image and the unchanged split metadata."""

import argparse
import hashlib
import io
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq
from PIL import Image

from prepare_retina_phase3 import SIZE, file_digest


def check_image(row):
    try:
        path = Path(row["standardized_path"])
        payload = path.read_bytes()
        if len(payload) != row["standardized_bytes"] or hashlib.sha256(payload).hexdigest() != row["standardized_sha256"]:
            raise ValueError("Output size or SHA-256 mismatch")
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            if image.size != (SIZE, SIZE) or image.mode != "RGB" or image.format != "JPEG":
                raise ValueError(f"Unexpected image format {image.size}, {image.mode}, {image.format}")
        return None
    except Exception as exc:
        return {"image_id": row["image_id"], "error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.perf_counter()
    summary_path = args.report_dir / "phase3_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if file_digest(args.source_manifest) != summary["manifest_sha256"]:
        raise ValueError("Source manifest changed.")
    original = {r["image_id"]: r for r in pq.read_table(args.source_manifest).to_pylist()}
    rows = pq.read_table(args.report_dir / "phase3_standardized_manifest.parquet").to_pylist()
    if len(rows) != len(original) or {r["image_id"] for r in rows} != set(original):
        raise ValueError("Output identity or count mismatch.")
    for row in rows:
        old = original[row["image_id"]]
        if any(row.get(k) != old.get(k) for k in old):
            raise ValueError(f"Source metadata changed for {row['image_id']}")
    paths = [str(Path(r["standardized_path"]).resolve()) for r in rows]
    root = (Path(summary["image_root"]) / "images").resolve()
    if len(set(paths)) != len(paths) or any(not Path(p).is_relative_to(root) for p in paths):
        raise ValueError("Duplicate or out-of-root output paths.")
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(check_image, rows), 1):
            if result:
                errors.append(result)
            if i % 10000 == 0:
                print(f"Verified {i:,}/{len(rows):,} outputs", flush=True)
    report = {"status": "failed" if errors else "passed", "rows": len(rows), "valid_outputs": len(rows) - len(errors),
              "invalid_outputs": len(errors), "split_rows": dict(Counter(r["split"] for r in rows)),
              "quality_flags_by_split": {s: dict(Counter(r["quality_flag"] for r in rows if r["split"] == s))
                                         for s in ("train", "val", "test")},
              "manifest_sha256": file_digest(args.report_dir / "phase3_standardized_manifest.parquet"),
              "elapsed_seconds": time.perf_counter() - start, "errors": errors}
    (args.report_dir / "phase3_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary["status"] = report["status"]
    summary["standardized_manifest_sha256"] = report["manifest_sha256"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2), flush=True)
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
