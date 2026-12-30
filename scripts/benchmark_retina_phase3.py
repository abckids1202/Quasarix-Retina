"""Measure standardized DataLoader and synthetic GPU training throughput."""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from torchvision import models

from prepare_retina_phase3 import file_digest
from retina_phase34_data import StandardizedRetinaDataset, initialize_worker


def raw_read_benchmark(rows):
    def read(row):
        return len(Path(row["standardized_path"]).read_bytes())

    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        size = sum(pool.map(read, rows))
    elapsed = time.perf_counter() - begin
    return {"images": len(rows), "seconds": elapsed, "images_per_second": len(rows) / elapsed,
            "mib_per_second": size / 2**20 / elapsed, "reader_threads": 4}


def loader_benchmark(rows, workers, batch, size):
    data = StandardizedRetinaDataset(rows, size, training=True)
    loader = DataLoader(data, batch_size=batch, num_workers=workers, pin_memory=True,
                        worker_init_fn=initialize_worker, persistent_workers=workers > 0,
                        timeout=120 if workers > 0 else 0)
    begin = time.perf_counter()
    iterator = iter(loader)
    next(iterator)
    startup = time.perf_counter() - begin
    count = 0
    begin = time.perf_counter()
    for images, _ in iterator:
        count += len(images)
    elapsed = time.perf_counter() - begin
    del iterator, loader
    return {"workers": workers, "startup_seconds": startup, "images": count,
            "seconds": elapsed, "images_per_second": count / elapsed}


def gpu_benchmark(batch, size):
    model = models.resnet18(weights=None, num_classes=5).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(batch, 3, size, size, device="cuda").to(memory_format=torch.channels_last)
    labels = torch.randint(0, 5, (batch,), device="cuda")

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(30):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    return {"images": 30 * batch, "seconds": elapsed, "images_per_second": 30 * batch / elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--sample", type=int, default=1024)
    args = parser.parse_args()
    validation = json.loads((args.report_dir / "phase3_validation.json").read_text(encoding="utf-8"))
    if validation["status"] != "passed" or not torch.cuda.is_available():
        raise RuntimeError("Passed Phase 3 validation and CUDA are required.")
    manifest = args.report_dir / "phase3_standardized_manifest.parquet"
    if file_digest(manifest) != validation["manifest_sha256"]:
        raise ValueError("Standardized manifest changed.")
    rows = [r for r in pq.read_table(manifest).to_pylist() if r["split"] == "train"]
    rows = random.Random(42).sample(rows, min(args.sample, len(rows)))
    torch.set_num_threads(1)
    raw_io = raw_read_benchmark(rows)
    results = []
    for workers in (0, 2):
        result = loader_benchmark(rows, workers, args.batch, args.image_size)
        results.append(result)
        print(json.dumps(result), flush=True)
    gpu = gpu_benchmark(args.batch, args.image_size)
    best = max(results, key=lambda r: r["images_per_second"])
    report = {"status": "passed", "manifest_sha256": validation["manifest_sha256"], "batch_size": args.batch,
              "image_size": args.image_size, "gpu": torch.cuda.get_device_name(0), "loaders": results,
              "synthetic_gpu_training": gpu, "selected_workers": best["workers"],
              "raw_read": raw_io,
              "sharding_recommended": (raw_io["images_per_second"] < gpu["images_per_second"]
                                       and best["images_per_second"] < gpu["images_per_second"]),
              "loader_faster_than_synthetic_gpu": best["images_per_second"] >= gpu["images_per_second"],
              "note": "Short warm-cache benchmark; actual training throughput is the final check. No test images were read."}
    (args.report_dir / "phase3_io_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
