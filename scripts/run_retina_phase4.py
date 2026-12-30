"""Run exactly one resumable training epoch and evaluate validation only."""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import models

from prepare_retina_phase3 import file_digest
from retina_phase34_data import StandardizedRetinaDataset, initialize_worker


def atomic_save(payload, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def focal_loss(logits, labels, weights):
    logp = F.log_softmax(logits.float(), dim=1)
    selected = logp.gather(1, labels[:, None]).squeeze(1)
    return (-weights[labels] * (1 - selected.exp()).pow(2) * selected).mean()


def make_loader(rows, args, training, order=None):
    dataset = StandardizedRetinaDataset(rows, args.image_size, training, args.seed)
    return DataLoader(dataset, batch_size=args.batch, sampler=order, shuffle=False,
                      num_workers=args.workers, pin_memory=True, worker_init_fn=initialize_worker,
                      persistent_workers=args.workers > 0, timeout=120 if args.workers > 0 else 0)


@torch.inference_mode()
def evaluate(model, loader, weights):
    model.eval()
    truths, predictions = [], []
    loss_sum = 0.0
    for images, labels in loader:
        images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images)
        loss_sum += float(focal_loss(logits, labels, weights)) * len(labels)
        truths.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    precision, recall, f1, support = precision_recall_fscore_support(
        truths, predictions, labels=list(range(5)), zero_division=0)
    return {"n": len(truths), "loss": loss_sum / len(truths),
            "accuracy": float(accuracy_score(truths, predictions)),
            "quadratic_weighted_kappa": float(cohen_kappa_score(truths, predictions, labels=list(range(5)), weights="quadratic")),
            "confusion_matrix": confusion_matrix(truths, predictions, labels=list(range(5))).tolist(),
            "per_class": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])} for i in range(5)},
            "macro_f1": float(f1.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this FP16 sanity run.")
    if min(args.batch, args.image_size) < 1 or args.workers < 0:
        parser.error("Invalid batch, image size or workers.")
    validation = json.loads((args.report_dir / "phase3_validation.json").read_text(encoding="utf-8"))
    manifest = args.report_dir / "phase3_standardized_manifest.parquet"
    if validation["status"] != "passed" or file_digest(manifest) != validation["manifest_sha256"]:
        raise ValueError("Phase 3 output did not pass validation or manifest changed.")
    benchmark = json.loads((args.report_dir / "phase3_io_benchmark.json").read_text(encoding="utf-8"))
    if benchmark["manifest_sha256"] != validation["manifest_sha256"] or benchmark["status"] != "passed":
        raise ValueError("A matching Phase 3 benchmark is required.")
    rows = pq.read_table(manifest).to_pylist()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val or {r["label"] for r in train} != set(range(5)) or {r["label"] for r in val} != set(range(5)):
        raise ValueError("Train and validation must contain all five grades.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    latest = args.run_dir / "latest.pt"
    if any(args.run_dir.iterdir()) and not args.resume:
        raise FileExistsError("Run directory is not empty. Use --resume or a new directory.")
    if args.resume and not latest.exists():
        raise FileNotFoundError("No completed checkpoint to resume.")
    signature = {"manifest_sha256": validation["manifest_sha256"], "batch": args.batch,
                 "image_size": args.image_size, "workers": args.workers, "seed": args.seed,
                 "model": "resnet18_imagenet", "loss": "sqrt_inverse_frequency_focal_gamma2", "epochs": 1}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    counts = np.bincount([r["label"] for r in train], minlength=5)
    weights_np = np.sqrt(len(train) / (5 * counts))
    weights_np /= np.average(weights_np, weights=counts)
    weights = torch.tensor(weights_np, dtype=torch.float32, device="cuda")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 5)
    model = model.cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    seen, running_loss = 0, 0.0
    if args.resume:
        state = torch.load(latest, map_location="cuda", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Checkpoint configuration differs.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        seen, running_loss = state["seen"], state["running_loss"]
    order = np.random.default_rng(args.seed).permutation(len(train)).tolist()

    def checkpoint():
        atomic_save({"signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "seen": seen, "running_loss": running_loss}, latest)

    print(f"CUDA={torch.cuda.get_device_name(0)}; train={len(train):,}; val={len(val):,}; batch={args.batch}; workers={args.workers}; resume_at={seen:,}", flush=True)
    print(f"Train grade counts={counts.tolist()}; focal weights={weights_np.tolist()}", flush=True)
    started, initial_seen = time.perf_counter(), seen
    model.train()
    if seen < len(train):
        loader = make_loader(train, args, True, order[seen:])
        for step, (images, labels) in enumerate(loader, 1):
            images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            labels = labels.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(images)
            loss = focal_loss(logits, labels, weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
            if step % 100 == 0:
                elapsed = time.perf_counter() - started
                print(f"train {seen:,}/{len(train):,}; loss={running_loss / seen:.4f}; {(seen - initial_seen) / elapsed:.1f} images/s", flush=True)
            if step % 500 == 0:
                checkpoint()
        del loader
    checkpoint()
    train_seconds = time.perf_counter() - started
    print("Training epoch complete; evaluating validation only.", flush=True)
    begin_val = time.perf_counter()
    metrics = evaluate(model, make_loader(val, args, False), weights)
    validation_seconds = time.perf_counter() - begin_val
    recalls = [metrics["per_class"][str(i)]["recall"] for i in range(5)]
    passed = all(r > 0 for r in recalls) and latest.is_file() and seen == len(train)
    report = {"status": "passed" if passed else "failed", "epochs_completed": 1, "test_evaluated": False,
              "checkpoint": str(latest.resolve()), "signature": signature, "gpu": torch.cuda.get_device_name(0),
              "train_rows": len(train), "validation_rows": len(val), "train_grade_counts": counts.tolist(),
              "quality_flag_counts": {"train": dict(Counter(r["quality_flag"] for r in train)),
                                      "val": dict(Counter(r["quality_flag"] for r in val))},
              "focal_weights": weights_np.tolist(), "train_loss": running_loss / seen,
              "train_seconds_this_invocation": train_seconds, "validation_seconds": validation_seconds,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "gate_checks": {"checkpoint_saved": latest.is_file(), "training_complete": seen == len(train),
                              "no_oom_or_loader_exception": True, "all_class_recall_positive": all(r > 0 for r in recalls)},
              "validation": metrics}
    (args.report_dir / "phase4_sanity_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
