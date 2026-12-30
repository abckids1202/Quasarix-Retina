"""Phase 7/8 controlled resolution experiments. All weights start random."""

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
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def prepare(data, cache):
    index = json.loads((data / "dataset_index.json").read_text(encoding="utf-8"))
    manifest = data / "phase6_manifest.csv"
    if sha(manifest) != index["portable_manifest_sha256"]:
        raise ValueError("Manifest checksum mismatch.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {r["relative_path"]: r["sha256"] for r in rows}
    if (len(rows) != index["rows"] or len(expected) != len(rows)
            or dict(Counter(r["split"] for r in rows)) != index["split_rows"]):
        raise ValueError("Manifest counts differ.")
    if any(not p.startswith("images/") or ".." in Path(p).parts or Path(p).is_absolute() for p in expected):
        raise ValueError("Unsafe image path.")
    if any(r["label"] not in {"0", "1", "2", "3", "4"} for r in rows):
        raise ValueError("Invalid grade.")
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "prepared.json"
    if marker.exists() and json.loads(marker.read_text())["manifest"] == index["portable_manifest_sha256"]:
        if not all((cache / p).is_file() for p in expected):
            raise ValueError("Incomplete image cache.")
    else:
        seen = set()

        def put(name, payload):
            if name not in expected or name in seen or hashlib.sha256(payload).hexdigest() != expected[name]:
                raise ValueError(f"Invalid image member {name}")
            target = cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            seen.add(name)

        for archive in sorted(data.glob("phase6_images_*.zip")):
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    put(member.filename, bundle.read(member))
            print(f"Extracted {archive.name}: {len(seen):,}/{len(expected):,}", flush=True)
        if len(seen) != len(expected):
            missing = {Path(p).name: p for p in expected if p not in seen}
            for path in data.rglob("*.jpg"):
                name = missing.get(path.name)
                if name and name not in seen:
                    put(name, path.read_bytes())
        if len(seen) != len(expected):
            raise ValueError("Missing images.")
        write_json(marker, {"manifest": index["portable_manifest_sha256"], "rows": len(rows)})
    return index, rows


class ScratchCNN(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 with a new five-grade head."""
    def __init__(self):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.backbone.classifier[1] = nn.Linear(self.backbone.classifier[1].in_features, 5)

    def forward(self, x):
        # Match the ImageNet normalization used by the pretrained weights.
        x = (x + 1) / 2
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return self.backbone((x - mean) / std)


class FundusDataset(Dataset):
    def __init__(self, rows, cache, size, training, seed, epoch):
        self.rows, self.cache, self.size = rows, cache, size
        self.training, self.seed, self.epoch = training, seed, epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.cache / row["relative_path"]) as image:
            image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            if self.training:
                rng = random.Random((self.seed << 48) ^ (self.epoch << 32) ^ i)
                if rng.random() < .5:
                    image = ImageOps.mirror(image)
                image = ImageEnhance.Brightness(image).enhance(rng.uniform(.95, 1.05))
                image = ImageEnhance.Contrast(image).enhance(rng.uniform(.95, 1.05))
            array = np.array(image, dtype=np.uint8, copy=True)
        x = torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1)
        return x, int(row["label"]), row["source_dataset"]


def make_loader(rows, args, training=False, epoch=0, seen=0):
    dataset = FundusDataset(rows, args.cache, args.size, training, args.seed, epoch)
    order = np.random.default_rng(args.seed + epoch).permutation(len(rows)).tolist()[seen:] if training else None
    generator = torch.Generator().manual_seed(args.seed + epoch)
    return DataLoader(dataset, batch_size=args.batch, sampler=order, shuffle=False, num_workers=args.workers,
                      pin_memory=args.device.startswith("cuda"), generator=generator,
                      timeout=120 if args.workers else 0)


def objective(logits, labels, weights):
    logits = logits.float()
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=.05)
    cumulative = torch.stack([torch.logsumexp(logits[:, k+1:], 1) - torch.logsumexp(logits[:, :k+1], 1)
                              for k in range(4)], 1)
    targets = (labels[:, None] > torch.arange(4, device=labels.device)).float()
    ordinal = F.binary_cross_entropy_with_logits(cumulative, targets, reduction="none").mean(1)
    return ((ce + .5 * ordinal) * weights[labels]).mean()


def metrics(y, pred):
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    qwk = float(cohen_kappa_score(y, pred, labels=list(range(5)), weights="quadratic"))
    return {"n": len(y), "accuracy": float(accuracy_score(y, pred)), "qwk": qwk if math.isfinite(qwk) else None,
            "macro_f1": float(f.mean()), "confusion_matrix": confusion_matrix(y, pred, labels=list(range(5))).tolist(),
            "per_class": {str(i): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                    "support": int(n[i])} for i in range(5)}}


@torch.inference_mode()
def evaluate(model, rows, args):
    model.eval()
    truth, predictions, sources = [], [], []
    for x, y, source in make_loader(rows, args):
        logits = model(x.to(args.device, non_blocking=True))  # FP32 validation
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite validation logits.")
        truth.extend(y.tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        sources.extend(source)
    result = metrics(truth, predictions)
    result["by_source"] = {s: metrics([y for y, name in zip(truth, sources) if name == s],
                                      [p for p, name in zip(predictions, sources) if name == s])
                           for s in sorted(set(sources))}
    return result


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def rng_state(cuda):
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng(state, cuda):
    torch.set_rng_state(state["cpu"])
    if cuda and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def check_fp16(args):
    if not args.device.startswith("cuda"):
        return

    def probe():
        model = ScratchCNN().cuda()
        if torch.cuda.device_count() >= 2:
            model = nn.DataParallel(model)
        x = torch.randn(args.batch, 3, args.size, args.size, device="cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            return bool(torch.isfinite(model(x)).all())

    passed = probe()
    if not passed and torch.backends.cudnn.enabled:
        torch.backends.cudnn.enabled = False
        torch.cuda.empty_cache()
        passed = probe()
    if not passed:
        raise RuntimeError("FP16 backend returned non-finite outputs.")
    write_json(args.output / "backend_report.json", {"fp16_probe": "passed",
               "cudnn_enabled": torch.backends.cudnn.enabled, "gpu_count": torch.cuda.device_count()})


def train(index, rows, args):
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    counts = np.bincount([int(r["label"]) for r in train_rows], minlength=5)
    if len(counts) != 5 or np.any(counts == 0) or set(r["label"] for r in val_rows) != set("01234"):
        raise ValueError("Training and validation must contain all five grades.")
    weights = np.sqrt(len(train_rows) / (5 * counts))
    weights /= np.average(weights, weights=counts)
    weights = torch.tensor(weights, dtype=torch.float32, device=args.device)
    cuda = args.device.startswith("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    signature = {"manifest_sha256": index["portable_manifest_sha256"], "runner_sha256": sha(__file__),
                 "size": args.size, "batch": args.batch, "seed": args.seed, "epochs": args.epochs,
                 "patience": args.patience, "lr": args.lr, "model": "efficientnet_b0_imagenet1k_v1",
                 "objective": "weighted_smoothed_ce_plus_ordinal_v1", "init_sha256": sha(args.init_checkpoint), "recipe": "d1_diff_lr_v1"}
    latest, best = args.output / "latest.pt", args.output / "best_qwk.pt"
    source = latest if latest.exists() else None
    if source is None and args.inputs:
        candidates = [p for p in args.inputs.rglob("latest.pt") if p.parent.name == args.output.name]
        if len(candidates) > 1:
            raise ValueError("Attach only one prior output for this experiment.")
        source = candidates[0] if candidates else None
    model = ScratchCNN().to(args.device)
    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(initial["model"], strict=True)
    del initial
    if cuda and torch.cuda.device_count() >= 2:
        model = nn.DataParallel(model)
    optimizer = torch.optim.AdamW([{"params": unwrap(model).backbone.features.parameters(), "lr": args.lr * .1},
                                   {"params": unwrap(model).backbone.classifier.parameters(), "lr": args.lr}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    epoch, seen, loss_sum, stale, best_qwk, best_f1, history = 0, 0, 0., 0, -float("inf"), -float("inf"), []
    if source:
        state = torch.load(source, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Resume signature differs. Use a new output directory.")
        unwrap(model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, seen, loss_sum, stale = (state[k] for k in ("epoch", "seen", "loss_sum", "stale"))
        best_qwk, best_f1, history = (state[k] for k in ("best_qwk", "best_f1", "history"))
        if source != latest:
            prior_best = source.with_name("best_qwk.pt")
            selected = torch.load(prior_best, map_location="cpu", weights_only=False)
            if selected["signature"] != signature:
                raise ValueError("Prior best checkpoint does not match this experiment.")
            write_json(args.output / "best_validation.json", selected["validation"])
            del selected
            shutil.copy2(prior_best, best)
        restore_rng(state["rng"], cuda)
    elif any(p.name != "backend_report.json" for p in args.output.iterdir()):
        raise ValueError("Output directory is not empty and has no checkpoint.")

    def checkpoint():
        save(latest, {"signature": signature, "model": unwrap(model).state_dict(),
                      "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch, "seen": seen, "loss_sum": loss_sum, "stale": stale,
                      "best_qwk": best_qwk, "best_f1": best_f1, "history": history, "rng": rng_state(cuda)})

    started = time.monotonic()
    steps = math.ceil(len(train_rows) / args.batch)
    print(f"EfficientNet-B0 D1, size={args.size}, GPU count={torch.cuda.device_count()}, resume epoch={epoch+1}, seen={seen:,}", flush=True)
    while epoch < args.epochs and stale < args.patience:
        model.train()
        accum = torch.tensor(loss_sum, device=args.device)
        if seen < len(train_rows):
            for x, y, _ in make_loader(train_rows, args, True, epoch, seen):
                step = epoch * steps + seen // args.batch
                warmup = 2 * steps
                factor = (step + 1) / warmup if step < warmup else .01 + .99 * .5 * (
                    1 + math.cos(math.pi * min(1, (step - warmup) / max(1, args.epochs * steps - warmup - 1))))
                optimizer.param_groups[0]["lr"] = args.lr * .1 * factor
                optimizer.param_groups[1]["lr"] = args.lr * factor
                x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    logits = model(x)
                loss = objective(logits, y, weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss. Last checkpoint retained.")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                accum += loss.detach() * len(y)
                seen += len(y)
                batch_number = math.ceil(seen / args.batch)
                if batch_number % 200 == 0:
                    print(f"epoch {epoch+1}/{args.epochs} {seen:,}/{len(train_rows):,} loss={float(accum)/seen:.4f}", flush=True)
                if batch_number % 500 == 0 or time.monotonic() - started >= args.session_hours * 3600:
                    loss_sum = float(accum)
                    checkpoint()
                    if time.monotonic() - started >= args.session_hours * 3600:
                        write_json(args.output / "status.json", {"status": "paused", "epoch": epoch, "seen": seen})
                        return
        loss_sum = float(accum)
        result = evaluate(model, val_rows, args)
        qwk, f1 = result["qwk"], result["macro_f1"]
        if qwk is None or not math.isfinite(f1):
            raise RuntimeError("Invalid validation metric.")
        if qwk > best_qwk or (qwk == best_qwk and f1 > best_f1):
            best_qwk, best_f1 = qwk, f1
            save(best, {"signature": signature, "model": unwrap(model).state_dict(), "epoch": epoch+1, "validation": result})
            write_json(args.output / "best_validation.json", result)
        previous = max((h["monitor"] for h in history), default=-float("inf"))
        monitor = .7 * qwk + .3 * f1
        stale = 0 if monitor > previous + 1e-4 else stale + 1
        history.append({"epoch": epoch+1, "train_loss": loss_sum / seen, "val_qwk": qwk,
                        "val_macro_f1": f1, "val_accuracy": result["accuracy"], "monitor": monitor})
        epoch, seen, loss_sum = epoch + 1, 0, 0.
        checkpoint()
        write_json(args.output / "history.json", history)
        print(f"epoch {epoch} val_qwk={qwk:.4f} macro_f1={f1:.4f} accuracy={result['accuracy']:.4f}", flush=True)
        if time.monotonic() - started >= args.session_hours * 3600:
            write_json(args.output / "status.json", {"status": "paused", "epoch": epoch, "seen": 0})
            return
    write_json(args.output / "status.json", {"status": "completed", "epochs": epoch, "best_val_qwk": best_qwk,
                                             "test_evaluated": False, "best_sha256": sha(best)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(384, 512), required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-hours", type=float, default=8)
    parser.add_argument("--require-two-gpus", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="Local synthetic smoke tests only.")
    args = parser.parse_args()
    if min(args.batch, args.epochs, args.patience) < 1 or args.workers < 0 or not 0 < args.session_hours <= 10:
        raise ValueError("Invalid training settings.")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required.")
    if args.require_two_gpus and torch.cuda.device_count() < 2:
        raise RuntimeError("Select GPU T4 x2.")
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=True)
    check_fp16(args)
    index, rows = prepare(args.data, args.cache)
    train(index, rows, args)


if __name__ == "__main__":
    main()

