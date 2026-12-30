"""Train up to 20 epochs, then evaluate the selected checkpoint on test once.

Use --resume after interruption. A persistent test-start marker prevents a
second held-out evaluation even if final evaluation is interrupted.
"""

import argparse
import contextlib
import ctypes
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import models

from prepare_retina_phase3 import file_digest
from retina_phase34_data import initialize_worker
from retina_phase5_model import Phase5Dataset, ordinal_objective

EPOCHS, PATIENCE, WARMUP_EPOCHS = 20, 5, 1


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def save_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


@contextlib.contextmanager
def awake_and_locked(run_dir):
    """Prevent idle sleep on Windows during this process and exclude concurrent runs."""
    lock = (run_dir / "training.lock").open("a+b")
    old_state = None
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            old_state = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        if old_state:
            ctypes.windll.kernel32.SetThreadExecutionState(old_state)
        lock.close()


def make_loader(rows, args, training=False, epoch=0, order=None):
    dataset = Phase5Dataset(rows, args.image_size, training, args.seed, epoch)
    return DataLoader(dataset, batch_size=args.batch, sampler=order, shuffle=False,
                      num_workers=args.workers, pin_memory=True, worker_init_fn=initialize_worker,
                      persistent_workers=args.workers > 0, timeout=120 if args.workers else 0)


def lr_at(step, total_steps, warmup_steps, base):
    if step < warmup_steps:
        return base * (.1 + .9 * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return base * (.01 + .99 * .5 * (1 + math.cos(math.pi * min(1, progress))))


@torch.inference_mode()
def evaluate(model, loader, weights, diagnose_amp=False):
    model.eval()
    truth, predicted = [], []
    loss_sum = torch.zeros((), device="cuda")
    amp_nonfinite_batches = 0
    for images, labels in loader:
        images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        if diagnose_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                amp_logits = model(images)
            amp_nonfinite_batches += int(not torch.isfinite(amp_logits).all())
        # Evaluate in FP32 to avoid half-precision activation overflow.
        logits = model(images)
        batch_loss = ordinal_objective(logits, labels, weights)
        if not torch.isfinite(logits).all() or not torch.isfinite(batch_loss):
            raise RuntimeError("Non-finite FP32 evaluation output or loss.")
        loss_sum += batch_loss * len(labels)
        truth.extend(labels.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(range(5)), zero_division=0)
    result = {"n": len(truth), "loss": float(loss_sum) / len(truth),
            "accuracy": float(accuracy_score(truth, predicted)),
            "qwk": float(cohen_kappa_score(truth, predicted, labels=list(range(5)), weights="quadratic")),
            "macro_f1": float(f1.mean()), "confusion_matrix": confusion_matrix(truth, predicted, labels=list(range(5))).tolist(),
            "per_class": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])} for i in range(5)}}
    if diagnose_amp:
        result["fp16_nonfinite_batches"] = amp_nonfinite_batches
    return result


def run(args):
    audit = json.loads((args.report_dir / "phase5_manifest_audit.json").read_text(encoding="utf-8"))
    manifest = args.report_dir / "phase5_manifest.parquet"
    if audit["status"] != "passed" or file_digest(manifest) != audit["manifest_sha256"]:
        raise ValueError("Phase 5 manifest failed validation or changed.")
    rows = pq.read_table(manifest).to_pylist()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if len(train) != audit["split_rows"]["train"] or len(val) != audit["split_rows"]["val"]:
        raise ValueError("Split counts differ from audit.")
    counts = np.bincount([r["label"] for r in train], minlength=5)
    if len(counts) != 5 or np.any(counts == 0) or {r["label"] for r in val} != set(range(5)):
        raise ValueError("All five grades are required in train and validation.")
    weight_array = np.sqrt(len(train) / (5 * counts))
    weight_array /= np.average(weight_array, weights=counts)
    weights = torch.tensor(weight_array, dtype=torch.float32, device="cuda")
    steps = math.ceil(len(train) / args.batch)
    base_lr = 3e-4 * math.sqrt(args.batch / 16)
    signature = {"manifest_sha256": audit["manifest_sha256"], "batch": args.batch, "workers": args.workers,
                 "image_size": args.image_size, "seed": args.seed, "epochs": EPOCHS, "patience": PATIENCE,
                 "base_lr": base_lr, "warmup_epochs": WARMUP_EPOCHS, "model": "resnet18_imagenet",
                 "objective": "smoothed_ce_0.05_plus_0.5_cumulative_ordinal_bce", "weights": "inverse_sqrt",
                 "evaluation_precision": "float32",
                 "early_stop": "0.7*qwk+0.3*macro_f1", "augmentation": "hflip_vflip_rotation360_jitter_v1"}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 5)
    model = model.cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    latest, best = args.run_dir / "latest.pt", args.run_dir / "best_qwk.pt"
    complete, test_started = args.run_dir / "training_complete.json", args.run_dir / "test_started.json"
    epoch, seen, loss_sum, history = 0, 0, 0.0, []
    best_qwk, best_f1, best_monitor, stale, best_epoch = -float("inf"), -float("inf"), -float("inf"), 0, 0
    if args.resume:
        if not latest.exists():
            raise FileNotFoundError("No latest checkpoint to resume.")
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Checkpoint settings or manifest differ.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, seen, loss_sum, history = state["epoch"], state["seen"], state["loss_sum"], state["history"]
        best_qwk, best_f1 = state["best_qwk"], state["best_f1"]
        best_monitor, stale, best_epoch = state["best_monitor"], state["stale"], state["best_epoch"]
        del state

    def save_latest():
        save_checkpoint(latest, {"signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "seen": seen, "loss_sum": loss_sum,
            "history": history, "best_qwk": best_qwk, "best_f1": best_f1, "best_monitor": best_monitor,
            "stale": stale, "best_epoch": best_epoch})

    print(f"GPU={torch.cuda.get_device_name(0)}; train={len(train):,}; val={len(val):,}; batch={args.batch}; workers={args.workers}; base_lr={base_lr:.6g}; resume_epoch={epoch + 1}, seen={seen:,}", flush=True)
    while epoch < EPOCHS and stale < PATIENCE and not complete.exists():
        started = time.perf_counter()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train)).tolist()
        model.train()
        accum = torch.tensor(loss_sum, device="cuda")
        if seen < len(train):
            loader = make_loader(train, args, True, epoch, order[seen:])
            for images, labels in loader:
                step = epoch * steps + seen // args.batch
                lr = lr_at(step, EPOCHS * steps, WARMUP_EPOCHS * steps, base_lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
                labels = labels.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(images)
                loss = ordinal_objective(logits, labels, weights)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                accum += loss.detach() * len(labels)
                seen += len(labels)
                batch_number = math.ceil(seen / args.batch)
                if batch_number % 200 == 0 or seen == len(train):
                    loss_sum = float(accum)
                    if not math.isfinite(loss_sum):
                        raise RuntimeError("Non-finite training loss; last good checkpoint retained.")
                    print(f"epoch {epoch + 1:02d}/{EPOCHS} train {seen:,}/{len(train):,} loss={loss_sum / seen:.4f} lr={lr:.6g}", flush=True)
                if batch_number % 500 == 0:
                    loss_sum = float(accum)
                    if not math.isfinite(loss_sum):
                        raise RuntimeError("Non-finite training loss.")
                    save_latest()
            del loader
        loss_sum = float(accum)
        metrics = evaluate(model, make_loader(val, args), weights)
        qwk, f1 = metrics["qwk"], metrics["macro_f1"]
        if not math.isfinite(qwk) or not math.isfinite(f1):
            raise RuntimeError("Non-finite validation metric.")
        epoch_number = epoch + 1
        monitor = .7 * qwk + .3 * f1
        if monitor > best_monitor + 1e-4:
            best_monitor, stale = monitor, 0
        else:
            stale += 1
        if qwk > best_qwk or (qwk == best_qwk and f1 > best_f1):
            best_qwk, best_f1, best_epoch = qwk, f1, epoch_number
            save_checkpoint(best, {"signature": signature, "model": model.state_dict(), "epoch": best_epoch,
                                   "validation": metrics})
        history.append({"epoch": epoch_number, "train_loss": loss_sum / seen, "val_qwk": qwk,
                        "val_macro_f1": f1, "val_accuracy": metrics["accuracy"], "val_loss": metrics["loss"],
                        "monitor": monitor, "stale_epochs": stale, "seconds": time.perf_counter() - started})
        epoch, seen, loss_sum = epoch_number, 0, 0.0
        save_latest()
        write_json(args.report_dir / "training_history.json", history)
        print(f"epoch {epoch:02d} val_qwk={qwk:.4f} macro_f1={f1:.4f} accuracy={metrics['accuracy']:.4f}; best_qwk={best_qwk:.4f} at {best_epoch}; patience={stale}/{PATIENCE}", flush=True)

    if not complete.exists():
        if not best.exists() or not history:
            raise RuntimeError("No selected checkpoint or completed epochs.")
        write_json(complete, {"epochs_completed": epoch, "reason": "early_stopping" if stale >= PATIENCE else "epoch_limit",
                             "best_epoch": best_epoch, "best_val_qwk": best_qwk, "best_val_macro_f1": best_f1,
                             "best_checkpoint_sha256": file_digest(best), "signature": signature})
    completion = json.loads(complete.read_text(encoding="utf-8"))
    if completion["signature"] != signature or file_digest(best) != completion["best_checkpoint_sha256"]:
        raise ValueError("Completed training checkpoint differs from the recorded selection.")
    final_report = args.report_dir / "final_test_report.json"
    if final_report.exists():
        print("Final test report already exists. No test evaluation repeated.", flush=True)
        return
    if test_started.exists():
        raise RuntimeError("A final test evaluation already started. It will not be repeated automatically.")
    selected = torch.load(best, map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model"])
    # Create the marker exclusively before reading any held-out test images.
    with test_started.open("x", encoding="utf-8") as stream:
        json.dump({"checkpoint_sha256": completion["best_checkpoint_sha256"], "epoch": best_epoch}, stream)
    print("Training finished. Evaluating the selected checkpoint on test once.", flush=True)
    test = [r for r in rows if r["split"] == "test"]
    if len(test) != audit["split_rows"]["test"]:
        raise ValueError("Test count differs from audit.")
    metrics = evaluate(model, make_loader(test, args), weights)
    report = {"status": "completed", "test_evaluations": 1, "selected_epoch": best_epoch,
              "checkpoint": str(best.resolve()), "checkpoint_sha256": completion["best_checkpoint_sha256"],
              "training": completion, "test": metrics,
              "limitations": "Internal split; unknown patient IDs and prior dataset use limit independence. Research only."}
    write_json(final_report, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.batch, args.image_size) < 1 or args.workers < 0:
        raise ValueError("CUDA and valid batch, image size and worker settings are required.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.run_dir.iterdir()):
        raise FileExistsError("Run directory is not empty. Use --resume or a new directory.")
    with awake_and_locked(args.run_dir):
        run(args)


if __name__ == "__main__":
    main()
