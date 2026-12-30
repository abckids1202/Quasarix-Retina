"""Resumable D6 source-family-weighted cross-entropy trial."""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_retina_d1 as d1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import pyarrow.parquet as pq

LINEAGE = ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet"


TRIALS = {
    "SWCE": ("b0", 384, "source_family_ce", True),
}


def source_family(row, lineage):
    source = row["source_dataset"]
    direct = {"APTOS_2019": "APTOS", "EyePACS": "EyePACS", "EyePACS_cropped": "EyePACS",
              "MMRDR_CFP": "MMRDR", "DDR_official_train": "DDR", "DeepDRiD_regular_train": "DeepDRiD"}
    if source in direct:
        return direct[source]
    rule = lineage.get(Path(row["relative_path"]).stem, "")
    if rule.startswith("Inherited APTOS_2019"):
        return "APTOS"
    if rule.startswith("Inherited EyePACS"):
        return "EyePACS"
    raise ValueError("Unresolved source family.")


class ConvNeXtGrader(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.backbone.classifier[2] = nn.Linear(self.backbone.classifier[2].in_features, 5)

    def forward(self, x):
        x = (x + 1) / 2
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return self.backbone((x - mean) / std)


def objective(logits, labels, weights, kind):
    if kind == "weighted_ordinal":
        return d1.objective(logits, labels, weights)
    if kind == "unweighted_ordinal":
        return d1.objective(logits, labels, torch.ones_like(weights))
    return F.cross_entropy(logits.float(), labels)


def make_model(architecture, init):
    model = d1.ScratchCNN() if architecture == "b0" else ConvNeXtGrader()
    if init:
        state = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
    return model


def run(args):
    architecture, size, loss_kind, task_init = TRIALS[args.trial]
    args.size = size
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu" and not args.allow_cpu:
        raise RuntimeError("CUDA is required. Check the GPU environment.")
    if task_init and not args.init_checkpoint.is_file():
        raise FileNotFoundError(args.init_checkpoint)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    index, rows = d1.prepare(args.data, args.cache)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    lineage = {r["image_id"]: r["mapping_rule"] for r in pq.read_table(
        LINEAGE, columns=["image_id", "mapping_rule"]).to_pylist()}
    for row in train:
        row["source_dataset"] = source_family(row, lineage)
    family_counts = {s: sum(r["source_dataset"] == s for r in train) for s in sorted({r["source_dataset"] for r in train})}
    source_weights = {s: float(np.clip((len(train) / (len(family_counts) * n)) ** .25, .75, 1.5))
                      for s, n in family_counts.items()}
    mean_weight = sum(source_weights[s] * n for s, n in family_counts.items()) / len(train)
    source_weights = {s: w / mean_weight for s, w in source_weights.items()}
    counts = np.bincount([int(r["label"]) for r in train], minlength=5)
    if len(counts) != 5 or np.any(counts == 0) or {r["label"] for r in val} != set("01234"):
        raise ValueError("Train and validation must contain all five grades.")
    weights = np.sqrt(len(train) / (5 * counts))
    weights /= np.average(weights, weights=counts)
    weights = torch.tensor(weights, dtype=torch.float32, device=args.device)
    signature = {
        "trial": args.trial, "runner_sha256": d1.sha(__file__), "data_code_sha256": d1.sha(d1.__file__),
        "manifest_sha256": index["portable_manifest_sha256"], "init_sha256": d1.sha(args.init_checkpoint) if task_init else None,
        "lineage_sha256": d1.sha(LINEAGE), "source_weights": source_weights,
        "architecture": architecture, "size": size, "objective": loss_kind, "epochs": args.epochs,
        "seed": args.seed, "batch": args.batch, "accumulate": args.accumulate, "lr": args.lr,
    }
    if args.check_only:
        print(json.dumps({"status": "preflight_passed", "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                          "train_rows": len(train), "validation_rows": len(val), "train_grade_counts": counts.tolist(),
                          "source_family_counts": family_counts, "source_weights": source_weights,
                          "manifest_sha256": index["portable_manifest_sha256"], "test_evaluated": False}, indent=2), flush=True)
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    if not latest.exists() and any(p.name not in ("backend_report.json",) for p in args.output.iterdir()):
        raise RuntimeError("Nonempty output without latest.pt. Preserve it and choose a new output directory.")
    model = make_model(architecture, args.init_checkpoint if task_init else None).to(args.device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.features.parameters(), "lr": args.lr * .1},
        {"params": model.backbone.classifier.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    epoch = seen = 0
    loss_sum = 0.
    history = []
    best_qwk = best_accuracy = -float("inf")
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise RuntimeError("Resume signature differs. Preserve this run and use a new output directory.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, seen, loss_sum = state["epoch"], state["seen"], state["loss_sum"]
        history, best_qwk, best_accuracy = state["history"], state["best_qwk"], state["best_accuracy"]
        d1.restore_rng(state["rng"], cuda)
        del state
        if history:
            d1.write_json(args.output / "history.json", history)
    def checkpoint():
        d1.save(latest, {"signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict(), "epoch": epoch, "seen": seen, "loss_sum": loss_sum,
                         "history": history, "best_qwk": best_qwk, "best_accuracy": best_accuracy,
                         "rng": d1.rng_state(cuda)})

    if not latest.exists():
        checkpoint()
    d1.write_json(args.output / "status.json", {"status": "running", "epoch": epoch, "seen": seen, "test_evaluated": False})
    start = time.monotonic()
    effective_batch = args.batch * args.accumulate
    steps = math.ceil(len(train) / effective_batch)
    print(f"D6 {args.trial} size={size} loss={loss_kind} resume_epoch={epoch+1} seen={seen:,}", flush=True)
    while epoch < args.epochs:
        if seen % effective_batch and seen != len(train):
            raise RuntimeError("Checkpoint is not at an optimizer boundary.")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = torch.tensor(loss_sum, device=args.device)
        if seen < len(train):
            for x, y, sources in d1.make_loader(train, args, True, epoch, seen):
                step = epoch * steps + seen // effective_batch
                warmup = max(1, steps // 2)
                factor = ((step + 1) / warmup if step < warmup else .01 + .99 * .5 *
                          (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, args.epochs * steps - warmup - 1)))))
                optimizer.param_groups[0]["lr"] = args.lr * .1 * factor
                optimizer.param_groups[1]["lr"] = args.lr * factor
                group_start = (seen // effective_batch) * effective_batch
                group_size = min(effective_batch, len(train) - group_start)
                x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    logits = model(x)
                sample_weights = torch.tensor([source_weights[s] for s in sources], device=args.device)
                loss = (F.cross_entropy(logits.float(), y, reduction="none") * sample_weights).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss. Last checkpoint retained.")
                scaler.scale(loss * len(y) / group_size).backward()
                accum_loss += loss.detach() * len(y)
                seen += len(y)
                boundary = seen % effective_batch == 0 or seen == len(train)
                if boundary:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if seen % (effective_batch * 500) == 0 or time.monotonic() - start >= args.session_hours * 3600:
                        loss_sum = float(accum_loss)
                        checkpoint()
                        if time.monotonic() - start >= args.session_hours * 3600:
                            d1.write_json(args.output / "status.json", {"status": "paused", "epoch": epoch, "seen": seen})
                            return 3
                    if seen % (effective_batch * 200) == 0:
                        print(f"epoch {epoch+1}/{args.epochs} {seen:,}/{len(train):,} loss={float(accum_loss)/seen:.4f}", flush=True)
        result = d1.evaluate(model, val, args)
        if result["qwk"] is None:
            raise RuntimeError("Invalid validation QWK.")
        epoch += 1
        row = {"epoch": epoch, "train_loss": float(accum_loss) / seen, "val_accuracy": result["accuracy"],
               "val_qwk": result["qwk"], "val_macro_f1": result["macro_f1"]}
        payload = {"signature": signature, "model": model.state_dict(), "epoch": epoch, "validation": result}
        if result["qwk"] > best_qwk:
            best_qwk = result["qwk"]
            d1.save(args.output / "best_qwk.pt", payload)
        if result["accuracy"] > best_accuracy:
            best_accuracy = result["accuracy"]
            d1.save(args.output / "best_accuracy.pt", payload)
        history.append(row)
        d1.write_json(args.output / f"validation_epoch_{epoch:03d}.json", result)
        seen, loss_sum = 0, 0.
        checkpoint()
        d1.write_json(args.output / "history.json", history)
        print(f"epoch {epoch} validation accuracy={100*result['accuracy']:.2f}% "
              f"QWK={result['qwk']:.4f} macro F1={100*result['macro_f1']:.2f}%", flush=True)
    d1.write_json(args.output / "status.json", {"status": "completed", "epochs": epoch, "test_evaluated": False,
                                               "best_qwk": best_qwk, "best_accuracy": best_accuracy})
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", choices=TRIALS, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, required=True)
    p.add_argument("--epochs", type=int, choices=(1, 2), default=2)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--session-hours", type=float, default=6)
    p.add_argument("--allow-cpu", action="store_true", help="For synthetic smoke tests only.")
    p.add_argument("--check-only", action="store_true", help="Verify data and GPU without training.")
    args = p.parse_args()
    if min(args.batch, args.accumulate) < 1 or args.workers < 0 or not 0 < args.session_hours <= 10 or args.lr <= 0:
        p.error("Invalid training settings.")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
