"""Compare safe data-loader settings for the full retinal training recipe."""

import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_full_batches import measure  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--timed-images", type=int, default=512, help="Multiple of 32")
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmarks"))
    args = parser.parse_args()
    if args.timed_images < 32 or args.timed_images % 32:
        parser.error("--timed-images must be a positive multiple of 32")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the project GPU environment.")
    frame = pd.read_csv(args.manifest, encoding="utf-8-sig", keep_default_na=False,
                        low_memory=False, usecols=["image_path", "grade", "sample_weight", "split"])
    train = frame[frame.split.eq("train")].copy()
    effective = train.groupby("grade").sample_weight.sum().reindex(range(5)).to_numpy(dtype=float)
    class_weights_np = (effective.sum() / (5 * effective)) ** 0.5
    class_weights_np /= (class_weights_np * effective).sum() / effective.sum()
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device="cuda")
    warmup = 128
    if len(train) < warmup + args.timed_images:
        raise ValueError("Not enough training images for the benchmark.")
    sample = train.sample(n=warmup + args.timed_images, random_state=42).reset_index(drop=True)

    configurations = [
        (8, 0, 0),
        (8, 2, 0), (8, 4, 0),
        (8, 2, 1), (8, 4, 1),
        (16, 2, 1), (32, 2, 1),
    ]
    original_threads = torch.get_num_threads()
    results = []
    print(f"Training rows={len(train):,}; {torch.cuda.get_device_name(0)}; workers=0 baseline is current recipe.", flush=True)
    for batch_size, workers, cpu_threads in configurations:
        torch.set_num_threads(cpu_threads or original_threads)
        try:
            rate, peak = measure(sample, batch_size, class_weights, warmup, args.timed_images, workers)
            result = {"batch_size": batch_size, "workers": workers, "cpu_threads": cpu_threads or original_threads,
                      "images_per_second": rate, "peak_cuda_allocated_mib": peak,
                      "estimated_training_epoch_hours": len(train) / rate / 3600,
                      "status": "complete"}
            print(f"batch={batch_size}; workers={workers}; CPU threads={result['cpu_threads']}: "
                  f"{rate:.1f} images/s; {result['estimated_training_epoch_hours']:.2f} h/epoch; "
                  f"peak={peak:.0f} MiB", flush=True)
        except torch.cuda.OutOfMemoryError:
            result = {"batch_size": batch_size, "workers": workers, "cpu_threads": cpu_threads or original_threads,
                      "status": "cuda_out_of_memory"}
            print(f"batch={batch_size}; workers={workers}; CPU threads={result['cpu_threads']}: CUDA out of memory", flush=True)
        results.append(result)
        gc.collect()
        torch.cuda.empty_cache()
    torch.set_num_threads(original_threads)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"created_at_local": datetime.now().astimezone().isoformat(), "manifest": str(args.manifest.resolve()),
              "train_rows": len(train), "gpu": torch.cuda.get_device_name(0), "timed_images_per_config": args.timed_images,
              "warmup_images_per_config": warmup, "training_only_estimates": True,
              "configurations": results,
              "note": "Short throughput samples guide a benchmark only. Verify full-epoch results and validation quality before adopting settings."}
    report_path = args.output / f"full_pipeline_benchmark_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Benchmark report: {report_path.resolve()}", flush=True)
    print("Validation, startup and final evaluation are additional. Batch changes may affect convergence.", flush=True)


if __name__ == "__main__":
    main()
