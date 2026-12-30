"""Probe isolated CUDA training batches and select a safe measured size."""

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path


def probe(batch, size):
    import torch
    from torchvision import models
    from retina_phase5_model import ordinal_objective

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    model = models.resnet18(weights=None, num_classes=5).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(batch, 3, size, size, device="cuda").to(memory_format=torch.channels_last)
    labels = torch.randint(0, 5, (batch,), device="cuda")
    weights = torch.ones(5, device="cuda")

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images)
        loss = ordinal_objective(logits, labels, weights)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(15):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    total = torch.cuda.get_device_properties(0).total_memory
    return {"batch": batch, "status": "ok", "images_per_second": 15 * batch / elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "total_mib": total / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--probe-batch", type=int)
    args = parser.parse_args()
    if args.probe_batch:
        try:
            result = probe(args.probe_batch, args.size)
        except Exception as exc:
            result = {"batch": args.probe_batch, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc()}
        print(json.dumps(result), flush=True)
        return
    if not args.output:
        parser.error("--output is required")
    results = []
    for batch in (16, 32, 48, 64):
        child = subprocess.run([sys.executable, __file__, "--probe-batch", str(batch), "--size", str(args.size)],
                               capture_output=True, text=True)
        try:
            result = json.loads(child.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            result = {"batch": batch, "status": "failed", "error": child.stderr[-2000:]}
        results.append(result)
        print(json.dumps(result), flush=True)
    safe = [r for r in results if r["status"] == "ok" and r["peak_allocated_mib"] <= .80 * r["total_mib"]
            and r["peak_reserved_mib"] <= .92 * r["total_mib"]]
    if not safe:
        raise RuntimeError("No batch size met the GPU memory headroom limits.")
    fastest = max(safe, key=lambda r: r["images_per_second"])
    larger = [r for r in safe if r["batch"] > 16 and r["images_per_second"] >= .95 * fastest["images_per_second"]]
    best = max(larger, key=lambda r: r["images_per_second"]) if larger else fastest
    report = {"status": "passed", "image_size": args.size, "probes": results,
              "selected_batch": best["batch"], "selection": "Prefer a batch above 16 within 5% of fastest safe throughput; allocated <=80%, reserved <=92%.",
              "note": "Synthetic GPU probe. Real epoch speed and memory can differ."}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected batch {best['batch']}", flush=True)


if __name__ == "__main__":
    main()
