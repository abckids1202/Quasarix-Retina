"""Compare Phase 5 augmented training loaders without reading test images."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from prepare_retina_phase3 import file_digest
from retina_phase34_data import initialize_worker
from retina_phase5_model import Phase5Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = [r for r in pq.read_table(args.manifest).to_pylist() if r["split"] == "train"]
    sample = random.Random(42).sample(train, min(1024, len(train)))
    results = []
    for workers in (2, 4):
        loader = DataLoader(Phase5Dataset(sample, training=True), batch_size=args.batch, num_workers=workers,
                            worker_init_fn=initialize_worker, pin_memory=True, timeout=120)
        start = time.perf_counter()
        iterator = iter(loader)
        first, _ = next(iterator)
        startup = time.perf_counter() - start
        begin, count = time.perf_counter(), 0
        for images, _ in iterator:
            count += len(images)
        elapsed = time.perf_counter() - begin
        results.append({"workers": workers, "startup_seconds": startup, "images": count,
                        "images_per_second": count / elapsed})
        del iterator, loader, first
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: r["images_per_second"])
    # Prefer two workers when the gain is under 10%, to reduce Windows spawn and RAM overhead.
    selected = 4 if best["workers"] == 4 and best["images_per_second"] >= 1.1 * results[0]["images_per_second"] else 2
    report = {"status": "passed", "manifest_sha256": file_digest(args.manifest), "batch": args.batch,
              "loaders": results, "selected_workers": selected, "note": "Training images only; short warm-cache sample."}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected {selected} workers", flush=True)


if __name__ == "__main__":
    main()
