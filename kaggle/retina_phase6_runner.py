"""Portable Kaggle runner for the Phase 5 retinal experiment."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import models

from retina_phase5_model import Phase5Dataset, ordinal_objective

EPOCHS, PATIENCE = 20, 5


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def prepare(data_root, cache):
    index = json.loads((data_root / "dataset_index.json").read_text(encoding="utf-8"))
    manifest = data_root / "phase6_manifest.csv"
    if sha(manifest) != index["portable_manifest_sha256"]:
        raise ValueError("Portable manifest checksum mismatch.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != index["rows"] or len({r["relative_path"] for r in rows}) != len(rows):
        raise ValueError("Manifest count or path uniqueness mismatch.")
    if any(r["label"] not in {"0", "1", "2", "3", "4"} or r["split"] not in {"train", "val", "test"} for r in rows):
        raise ValueError("Invalid grade or split in portable manifest.")
    expected = {r["relative_path"]: r["sha256"] for r in rows}
    if any(not p.startswith("images/") or ".." in Path(p).parts or Path(p).is_absolute() for p in expected):
        raise ValueError("Unsafe relative image path.")
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "prepared.json"
    if marker.exists() and json.loads(marker.read_text())["manifest_sha256"] == index["portable_manifest_sha256"]:
        if not all((cache / p).is_file() for p in expected):
            raise ValueError("Prepared image cache is incomplete. Use a fresh cache directory.")
    else:
        seen = set()
        for archive in sorted(data_root.glob("phase6_images_*.zip")):
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    name = member.filename
                    if name not in expected or name in seen:
                        raise ValueError(f"Unexpected or repeated archive member: {name}")
                    payload = bundle.read(member)
                    if hashlib.sha256(payload).hexdigest() != expected[name]:
                        raise ValueError(f"Image checksum mismatch: {name}")
                    target = cache / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
                    seen.add(name)
            print(f"Extracted {archive.name}; {len(seen):,}/{len(expected):,}", flush=True)
        # Kaggle can unpack uploaded ZIPs when mounting a dataset. Accept the
        # extracted members too, while preserving the same per-image checks.
        if seen != set(expected):
            missing = set(expected) - seen
            by_name = {Path(p).name: p for p in missing}
            if len(by_name) != len(missing):
                raise ValueError("Image basenames are not unique.")
            for source in data_root.rglob("*.jpg"):
                name = by_name.get(source.name)
                if name is None or name in seen:
                    continue
                payload = source.read_bytes()
                if hashlib.sha256(payload).hexdigest() != expected[name]:
                    raise ValueError(f"Extracted image checksum mismatch: {name}")
                target = cache / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                seen.add(name)
        if seen != set(expected):
            raise ValueError("Image archives do not cover the manifest.")
        write_json(marker, {"manifest_sha256": index["portable_manifest_sha256"], "rows": len(rows)})
    for row in rows:
        row["label"] = int(row["label"])
        row["standardized_path"] = str(cache / row["relative_path"])
    if dict(Counter(r["split"] for r in rows)) != index["split_rows"]:
        raise ValueError("Split counts differ from dataset index.")
    return index, rows


def unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def make_model(initial_state=None):
    model = models.resnet18(weights=None if initial_state is not None else models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 5)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model = model.cuda().to(memory_format=torch.channels_last)
    return torch.nn.DataParallel(model) if torch.cuda.device_count() >= 2 else model


def configure_precision(args):
    """Check FP16 kernels before training, including on both GPUs."""
    def probe():
        net = models.resnet18(weights=None, num_classes=5).cuda().train()
        net = net.to(memory_format=torch.channels_last)
        if torch.cuda.device_count() >= 2:
            net = torch.nn.DataParallel(net)
        images = torch.randn(args.batch, 3, args.size, args.size, device="cuda")
        images = images.to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            return bool(torch.isfinite(net(images)).all())

    initial = torch.backends.cudnn.enabled
    passed = probe()
    if not passed and initial:
        torch.backends.cudnn.enabled = False
        torch.cuda.empty_cache()
        passed = probe()
        print("FP16 probe failed with cuDNN. Disabled cuDNN for this process.", flush=True)
    if not passed:
        raise RuntimeError("FP16 kernels returned non-finite values with both backends.")
    write_json(args.output / "backend_report.json", {"fp16_probe": "passed",
        "cudnn_enabled": torch.backends.cudnn.enabled, "gpu_count": torch.cuda.device_count()})


def loader(rows, args, training=False, epoch=0, order=None):
    return DataLoader(Phase5Dataset(rows, args.size, training, args.seed, epoch), batch_size=args.batch,
                      sampler=order, shuffle=False, num_workers=args.workers, pin_memory=True,
                      persistent_workers=args.workers > 0, timeout=120 if args.workers else 0)


def weights_for(train):
    counts = np.bincount([r["label"] for r in train], minlength=5)
    if len(counts) != 5 or np.any(counts == 0):
        raise ValueError("Training requires all five grades.")
    w = np.sqrt(len(train) / (5 * counts))
    w /= np.average(w, weights=counts)
    return torch.tensor(w, dtype=torch.float32, device="cuda")


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (.1 + .9 * (step + 1) / warmup)
    progress = (step - warmup) / max(1, total - warmup - 1)
    return base * (.01 + .99 * .5 * (1 + math.cos(math.pi * min(1, progress))))


@torch.inference_mode()
def evaluate(model, data, args, weights):
    model.eval()
    truth, prediction = [], []
    loss_sum = torch.zeros((), device="cuda")
    for images, labels in loader(data, args):
        images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        logits = model(images)  # FP32 validation and test
        loss = ordinal_objective(logits, labels, weights)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError("Non-finite FP32 evaluation.")
        loss_sum += loss * len(labels)
        truth.extend(labels.cpu().tolist())
        prediction.extend(logits.argmax(1).cpu().tolist())
    p, r, f, n = precision_recall_fscore_support(truth, prediction, labels=list(range(5)), zero_division=0)
    return {"n": len(truth), "loss": float(loss_sum) / len(truth), "accuracy": float(accuracy_score(truth, prediction)),
            "qwk": float(cohen_kappa_score(truth, prediction, labels=list(range(5)), weights="quadratic")),
            "macro_f1": float(f.mean()), "confusion_matrix": confusion_matrix(truth, prediction, labels=list(range(5))).tolist(),
            "per_class": {str(i): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
                          for i in range(5)}}


def find_resume(data_root, output):
    if (output / "latest.pt").exists():
        return output / "latest.pt", output / "best_qwk.pt", "working"
    attached = sorted(p for p in Path("/kaggle/input").rglob("latest.pt") if p.parent.name == "retina_phase6")
    if len(attached) > 1:
        raise RuntimeError("Attach only one prior Phase 6 output version.")
    if attached:
        if (attached[0].parent / "test_started.json").exists() or (attached[0].parent / "final_test_report.json").exists():
            raise RuntimeError("Attached run has already accessed test. Do not repeat evaluation.")
        return attached[0], attached[0].with_name("best_qwk.pt"), "attached"
    initial = data_root / "resume_latest.pt"
    if initial.exists():
        return initial, data_root / "resume_best_qwk.pt", "local_phase5_export"
    return None, None, "fresh"


def benchmark(rows, args):
    """Measure the training loader and GPU separately without touching test."""
    train_rows = [r for r in rows if r["split"] == "train"]
    sample = random.Random(args.seed).sample(train_rows, min(1024, len(train_rows)))
    original_workers = args.workers
    loader_rates = {}
    for workers in (2, 4):
        args.workers = workers
        batches = loader(sample, args, True)
        iterator = iter(batches)
        next(iterator)  # worker startup is excluded
        start = time.monotonic()
        count = sum(len(labels) for _, labels in iterator)
        elapsed = time.monotonic() - start
        loader_rates[str(workers)] = count / elapsed
        del iterator, batches
    args.workers = original_workers
    gpu_rates = {}
    for batch in sorted({args.batch, 64, 128}):
        model = optimizer = images = labels = loss = None
        try:
            torch.cuda.empty_cache()
            for device in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device)
            model = models.resnet18(weights=None, num_classes=5).cuda().to(memory_format=torch.channels_last)
            if torch.cuda.device_count() >= 2:
                model = torch.nn.DataParallel(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            images = torch.randn(batch, 3, args.size, args.size, device="cuda").to(memory_format=torch.channels_last)
            labels = torch.arange(batch, device="cuda") % 5
            scaler = torch.amp.GradScaler("cuda")
            weights = torch.ones(5, device="cuda")
            for step in range(12):
                if step == 4:
                    for device in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(device)
                    start = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ordinal_objective(model(images), labels, weights)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
            gpu_rates[str(batch)] = {"images_per_second": 8 * batch / (time.monotonic() - start),
                "peak_mib_per_gpu": [round(torch.cuda.max_memory_allocated(d) / 2**20) for d in range(torch.cuda.device_count())]}
        except torch.cuda.OutOfMemoryError:
            gpu_rates[str(batch)] = {"status": "out_of_memory"}
        finally:
            del model, optimizer, images, labels, loss
            torch.cuda.empty_cache()
    workers = int(max(loader_rates, key=loader_rates.get))
    report = {"loader_images_per_second": loader_rates, "synthetic_gpu_training": gpu_rates,
              "recommended_workers": workers, "resume_batch": args.batch,
              "note": "Batch remains fixed for checkpoint and learning-rate schedule compatibility. Short benchmarks vary."}
    write_json(args.output / "benchmark_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def dry_run(index, rows, args):
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    rng = random.Random(args.seed)
    sample, validation = rng.sample(train, min(512, len(train))), rng.sample(val, min(128, len(val)))
    initial = args.data / "resume_latest.pt"
    if initial.exists() and sha(initial) != index["resume_latest_sha256"]:
        raise ValueError("Bundled resume checkpoint checksum mismatch.")
    state = torch.load(initial, map_location="cpu", weights_only=False) if initial.exists() else None
    if state and state.get("portable_manifest_sha256") != index["portable_manifest_sha256"]:
        raise ValueError("Dry-run checkpoint manifest differs.")
    model = make_model(state["model"] if state else None)
    used = set()
    hook = unwrap(model).register_forward_hook(lambda module, inp, out: used.add(inp[0].device.index))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    weights = weights_for(train)
    model.train()
    for images, labels in loader(sample, args, True):
        images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images)
            loss = ordinal_objective(logits, labels, weights)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite dry-run loss.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    hook.remove()
    metrics = evaluate(model, validation, args, weights)
    save(args.output / "dry_run.pt", {"model": unwrap(model).state_dict()})
    check = torch.load(args.output / "dry_run.pt", map_location="cpu", weights_only=False)
    unwrap(model).load_state_dict(check["model"])
    if args.require_two_gpus and len(used) < 2:
        raise RuntimeError("Dry run did not use both GPUs.")
    write_json(args.output / "dry_run_report.json", {"status": "passed", "train_rows": len(sample),
        "validation_rows": len(validation), "gpu_devices_used": sorted(used), "checkpoint_reloaded": True,
        "validation_precision": "float32", "validation": metrics, "test_evaluated": False})
    print("Dry run passed.", flush=True)


def train(index, rows, args):
    dry = json.loads((args.output / "dry_run_report.json").read_text(encoding="utf-8"))
    if dry["status"] != "passed":
        raise RuntimeError("A passing dry run is required.")
    train_rows = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    latest, best = args.output / "latest.pt", args.output / "best_qwk.pt"
    source, source_best, origin = find_resume(args.data, args.output)
    if origin == "local_phase5_export" and (sha(source) != index["resume_latest_sha256"] or sha(source_best) != index["resume_best_sha256"]):
        raise ValueError("Bundled resume checksums differ from the dataset index.")
    state = torch.load(source, map_location="cpu", weights_only=False) if source else None
    if state:
        if state.get("portable_manifest_sha256") != index["portable_manifest_sha256"] or state["signature"]["manifest_sha256"] != index["source_manifest_sha256"]:
            raise ValueError("Checkpoint does not match this portable dataset.")
        sig = state["signature"]
        if (sig["batch"], sig["image_size"], sig["seed"], sig["epochs"], sig["patience"]) != (args.batch, args.size, args.seed, EPOCHS, PATIENCE):
            raise ValueError("Resume settings differ from the checkpoint.")
        if state["best_epoch"]:
            if not source_best.exists():
                raise FileNotFoundError("Resume requires the matching best_qwk.pt.")
            selected = torch.load(source_best, map_location="cpu", weights_only=False)
            if selected.get("portable_manifest_sha256") != index["portable_manifest_sha256"] or selected["epoch"] != state["best_epoch"]:
                raise ValueError("Resume best checkpoint does not match latest.")
            del selected
            if origin != "working":
                shutil.copy2(source_best, best)
    model = make_model(state["model"] if state else None)
    base = .0003 * math.sqrt(args.batch / 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    weights = weights_for(train_rows)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, seen, loss_sum, history = state["epoch"], state["seen"], state["loss_sum"], state["history"]
        best_qwk, best_f1, monitor, stale, best_epoch = (state[k] for k in ("best_qwk", "best_f1", "best_monitor", "stale", "best_epoch"))
        signature = state["signature"]
    else:
        epoch, seen, loss_sum, history = 0, 0, 0., []
        best_qwk = best_f1 = monitor = -float("inf")
        stale = best_epoch = 0
        signature = {"manifest_sha256": index["source_manifest_sha256"], "batch": args.batch, "workers": args.workers,
            "image_size": args.size, "seed": args.seed, "epochs": EPOCHS, "patience": PATIENCE, "base_lr": base,
            "warmup_epochs": 1, "model": "resnet18_imagenet", "objective": "smoothed_ce_0.05_plus_0.5_cumulative_ordinal_bce",
            "weights": "inverse_sqrt", "evaluation_precision": "float32", "early_stop": "0.7*qwk+0.3*macro_f1",
            "augmentation": "hflip_vflip_rotation360_jitter_v1"}
    portable = index["portable_manifest_sha256"]

    def checkpoint():
        save(latest, {"signature": signature, "portable_manifest_sha256": portable, "model": unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "seen": seen,
            "loss_sum": loss_sum, "history": history, "best_qwk": best_qwk, "best_f1": best_f1,
            "best_monitor": monitor, "stale": stale, "best_epoch": best_epoch})

    start = time.monotonic()
    steps = math.ceil(len(train_rows) / args.batch)
    print(f"Resume source={origin}; epoch={epoch + 1}; seen={seen:,}; GPUs={torch.cuda.device_count()}", flush=True)
    while epoch < EPOCHS and stale < PATIENCE:
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_rows)).tolist()
        accum = torch.tensor(loss_sum, device="cuda")
        model.train()
        if seen < len(train_rows):
            for images, labels in loader(train_rows, args, True, epoch, order[seen:]):
                step = epoch * steps + seen // args.batch
                lr = lr_at(step, EPOCHS * steps, steps, base)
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
                if batch_number % 200 == 0:
                    loss_sum = float(accum)
                    if not math.isfinite(loss_sum):
                        raise RuntimeError("Non-finite training loss; last checkpoint retained.")
                    print(f"epoch {epoch + 1:02d}/{EPOCHS} {seen:,}/{len(train_rows):,} loss={loss_sum / seen:.4f}", flush=True)
                if batch_number % 500 == 0 or time.monotonic() - start >= args.session_hours * 3600:
                    loss_sum = float(accum)
                    if not math.isfinite(loss_sum):
                        raise RuntimeError("Non-finite training loss.")
                    checkpoint()
                    if time.monotonic() - start >= args.session_hours * 3600:
                        write_json(args.output / "session_status.json", {"status": "paused", "epoch": epoch, "seen": seen,
                            "reason": "session time guard", "test_evaluated": False})
                        print("Session guard reached. Save this notebook version and attach its output to resume.", flush=True)
                        return
        loss_sum = float(accum)
        metrics = evaluate(model, val, args, weights)
        qwk, f1 = metrics["qwk"], metrics["macro_f1"]
        if not math.isfinite(qwk) or not math.isfinite(f1):
            raise RuntimeError("Non-finite validation metric.")
        score = .7 * qwk + .3 * f1
        if score > monitor + 1e-4:
            monitor, stale = score, 0
        else:
            stale += 1
        if qwk > best_qwk or (qwk == best_qwk and f1 > best_f1):
            best_qwk, best_f1, best_epoch = qwk, f1, epoch + 1
            save(best, {"signature": signature, "portable_manifest_sha256": portable,
                        "model": unwrap(model).state_dict(), "epoch": best_epoch, "validation": metrics})
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / seen, "val_qwk": qwk,
                        "val_macro_f1": f1, "val_accuracy": metrics["accuracy"], "monitor": score, "stale_epochs": stale})
        epoch, seen, loss_sum = epoch + 1, 0, 0.
        checkpoint()
        write_json(args.output / "training_history.json", history)
        print(f"epoch {epoch:02d} qwk={qwk:.4f} macro_f1={f1:.4f} best={best_qwk:.4f} patience={stale}/{PATIENCE}", flush=True)
    completion = args.output / "training_complete.json"
    marker, report = args.output / "test_started.json", args.output / "final_test_report.json"
    if report.exists():
        print("Final test report exists. Test will not be repeated.", flush=True)
        return
    if marker.exists():
        raise RuntimeError("Test evaluation already started. It will not be repeated automatically.")
    write_json(completion, {"epochs_completed": epoch, "best_epoch": best_epoch, "best_val_qwk": best_qwk,
        "best_val_macro_f1": best_f1, "reason": "early_stopping" if stale >= PATIENCE else "epoch_limit", "best_sha256": sha(best)})
    selected = torch.load(best, map_location="cpu", weights_only=False)
    if selected["epoch"] != best_epoch or selected.get("portable_manifest_sha256") != portable:
        raise ValueError("Selected checkpoint mismatch.")
    unwrap(model).load_state_dict(selected["model"])
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"checkpoint_sha256": sha(best), "epoch": best_epoch}, stream)
    test = [r for r in rows if r["split"] == "test"]
    metrics = evaluate(model, test, args, weights)
    write_json(report, {"status": "completed", "test_evaluations": 1, "selected_epoch": best_epoch,
        "checkpoint_sha256": sha(best), "test": metrics, "limitations": "Internal split with unknown patient IDs; research only."})
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("benchmark", "dry-run", "train"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/retina_phase6_data"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/retina_phase6"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-hours", type=float, default=8)
    parser.add_argument("--require-two-gpus", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or (args.require_two_gpus and torch.cuda.device_count() < 2):
        raise RuntimeError("Select the Kaggle GPU T4 x2 accelerator before running.")
    if args.batch < 2 or args.workers < 0 or not 0 < args.session_hours <= 10:
        raise ValueError("Invalid batch, workers or session budget.")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)
    configure_precision(args)
    index, rows = prepare(args.data, args.cache)
    if args.mode == "benchmark":
        benchmark(rows, args)
    elif args.mode == "dry-run":
        dry_run(index, rows, args)
    else:
        train(index, rows, args)


if __name__ == "__main__":
    main()
