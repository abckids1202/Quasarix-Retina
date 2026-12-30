"""Measure full-training throughput for batch sizes 4 and 8 without saving a model."""

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_full_retina import FullDataset  # noqa: E402


def measure(frame, batch_size, class_weights, warmup_images, timed_images, workers=0):
    torch.manual_seed(42)
    loader = DataLoader(FullDataset(frame, 224, True), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 5)
    model.cuda().train()
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 1e-4},
                                   {"params": model.fc.parameters(), "lr": 3e-4}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    torch.cuda.reset_peak_memory_stats()
    seen = 0
    start = None
    for images, grades, sample_weights in loader:
        if seen == warmup_images:
            torch.cuda.synchronize()
            start = time.perf_counter()
        images, grades = images.cuda(non_blocking=True), grades.cuda(non_blocking=True)
        sample_weights = sample_weights.float().cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images)
            loss = (F.cross_entropy(logits, grades, weight=class_weights, reduction="none") * sample_weights).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss.detach().item()  # Match the full trainer's per-step synchronization.
        seen += len(grades)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return timed_images / elapsed, torch.cuda.max_memory_allocated() / 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--timed-images", type=int, default=512, help="Multiple of 8")
    args = parser.parse_args()
    if args.timed_images < 8 or args.timed_images % 8:
        parser.error("--timed-images must be a positive multiple of 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the project GPU environment.")
    frame = pd.read_csv(args.manifest, encoding="utf-8-sig", keep_default_na=False,
                        low_memory=False, usecols=["image_path", "grade", "sample_weight", "split"])
    train = frame[frame.split.eq("train")].copy()
    effective = train.groupby("grade").sample_weight.sum().reindex(range(5)).to_numpy(dtype=float)
    weight = (effective.sum() / (5 * effective)) ** 0.5
    weight /= (weight * effective).sum() / effective.sum()
    class_weights = torch.tensor(weight, dtype=torch.float32, device="cuda")
    warmup = 128
    if len(train) < warmup + args.timed_images:
        raise ValueError("Not enough training images for the benchmark.")
    sample = train.sample(n=warmup + args.timed_images, random_state=42).reset_index(drop=True)
    rates = {4: [], 8: []}
    print(f"Training rows={len(train):,}; {torch.cuda.get_device_name(0)}. Only training images are read.", flush=True)
    for batch_size in (4, 8, 8, 4):
        try:
            rate, peak = measure(sample, batch_size, class_weights, warmup, args.timed_images)
            rates[batch_size].append(rate)
            print(f"batch={batch_size}: {rate:.1f} images/s, peak allocated={peak:.0f} MiB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"batch={batch_size}: CUDA out of memory", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    for batch_size in (4, 8):
        if rates[batch_size]:
            rate = statistics.median(rates[batch_size])
            print(f"batch={batch_size}: estimated training-only epoch {len(train) / rate / 3600:.2f} hours", flush=True)
    if rates[4] and rates[8]:
        print(f"Batch 8 / batch 4 throughput: {statistics.median(rates[8]) / statistics.median(rates[4]):.2f}x", flush=True)
    print("Validation, startup and final evaluation are additional. Short samples can vary.", flush=True)


if __name__ == "__main__":
    main()
