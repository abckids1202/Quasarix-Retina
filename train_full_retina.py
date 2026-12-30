"""Train a five-grade model from the audited full manifest on CUDA."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from train_combined_multiclass import (
    atomic_torch_save, file_sha256, restore_rng_state, save_rng_state, seed_everything, write_history,
)


class FullDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, size: int, training: bool):
        self.paths = frame.image_path.tolist()
        self.grades = frame.grade.astype(int).tolist()
        self.weights = frame.sample_weight.astype(float).tolist()
        self.size = size
        self.training = training
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
            if self.training and torch.rand(()).item() < 0.5:
                image = ImageOps.mirror(image)
            tensor = self.to_tensor(image)
        return tensor, self.grades[index], self.weights[index]


def qwk(y, pred):
    if len(np.unique(y)) < 2:
        return None
    value = float(cohen_kappa_score(y, pred, labels=[0, 1, 2, 3, 4], weights="quadratic"))
    return value if math.isfinite(value) else None


def metrics(y, pred):
    labels = [0, 1, 2, 3, 4]
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "quadratic_weighted_kappa": qwk(y, pred),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "per_grade_recall": recall_score(y, pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "mean_absolute_grade_error": float(np.abs(y - pred).mean()),
    }


@torch.inference_mode()
def evaluate(model, loader, frame, amp, keep_probabilities=False):
    model.eval()
    predictions, probabilities = [], []
    for images, _, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(images.cuda(non_blocking=True))
        probs = torch.softmax(logits.float(), dim=1)
        predictions.append(probs.argmax(dim=1).cpu().numpy())
        if keep_probabilities:
            probabilities.append(probs.cpu().numpy())
    pred = np.concatenate(predictions)
    truth = frame.grade.to_numpy(dtype=int)
    result = metrics(truth, pred)
    by_source = {}
    for source in sorted(frame.source.unique()):
        mask = frame.source.to_numpy() == source
        by_source[source] = metrics(truth[mask], pred[mask])
    scores = [m["quadratic_weighted_kappa"] for m in by_source.values()
              if m["n"] >= 20 and m["quadratic_weighted_kappa"] is not None]
    result["mean_source_qwk"] = float(np.mean(scores)) if scores else result["quadratic_weighted_kappa"]
    accuracies = [m["accuracy"] for m in by_source.values() if m["n"] >= 20]
    result["mean_source_accuracy"] = float(np.mean(accuracies)) if accuracies else result["accuracy"]
    result["accuracy_target"] = 0.98
    result["meets_accuracy_target"] = result["accuracy"] >= 0.98
    result["by_source"] = by_source
    return result, pred, np.concatenate(probabilities) if keep_probabilities else None


def save_predictions(path, frame, pred, probs):
    out = frame[["image_path", "source", "grade", "split", "split_group_id"]].copy()
    out["predicted_grade"] = pred
    for grade in range(5):
        out[f"p_grade_{grade}"] = probs[:, grade]
    out.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=0, help="Main PyTorch CPU threads; 0 keeps the system default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hours", type=float, default=30, help="Approximate budget checked at epoch boundaries; 0 disables it")
    parser.add_argument("--selection", choices=["mean_source_accuracy", "mean_source_qwk"], default="mean_source_accuracy")
    parser.add_argument("--uncertain-weight-cap", type=float, default=0.20,
                        help="Maximum share of training sample weight from unresolved labels")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use the project .venv-gpu Python.")
    if (min(args.epochs, args.patience, args.batch_size, args.image_size) < 1 or args.workers < 0 or args.cpu_threads < 0
            or args.max_hours < 0 or not 0 < args.uncertain_weight_cap <= 1):
        raise ValueError("Invalid training settings.")
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    manifest_hash = file_sha256(args.manifest)
    frame = pd.read_csv(args.manifest, encoding="utf-8-sig", keep_default_na=False, low_memory=False)
    required = {"image_path", "grade", "source", "split", "sample_weight", "split_group_id", "sha256", "label_status"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Manifest missing columns {sorted(required - set(frame.columns))}")
    if set(frame.grade.astype(int)) != set(range(5)) or not set(frame.split).issubset({"train", "val", "test"}):
        raise ValueError("Expected grades 0–4 and train/val/test splits.")
    if (frame.groupby("split_group_id").split.nunique() > 1).any() or (frame.groupby("sha256").split.nunique() > 1).any():
        raise ValueError("A split group or exact hash crosses partitions.")
    if (frame.sample_weight.astype(float) <= 0).any():
        raise ValueError("All sample weights must be positive.")
    print(f"Checking {len(frame):,} image paths...", flush=True)
    for path in frame.image_path:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    parts = {s: frame[frame.split.eq(s)].reset_index(drop=True) for s in ("train", "val", "test")}
    if any(set(part.grade.astype(int)) != set(range(5)) for part in parts.values()):
        raise ValueError("Each split must contain all five grades.")

    # Keep all selected training rows while limiting the combined influence of
    # labels that could not be linked to a source annotation.
    train = parts["train"]
    uncertain = train.label_status.eq("provisional_folder_label") | (
        train.label_status.eq("provisional_source_label") & ~train.source.isin(["Moredataset1", "MMRDR_CFP"]))
    sample_weights = train.sample_weight.astype(float).copy()
    uncertain_mass = float(sample_weights[uncertain].sum())
    trusted_mass = float(sample_weights[~uncertain].sum())
    if not trusted_mass:
        raise ValueError("No source-linked training labels remain.")
    max_mass = trusted_mass * args.uncertain_weight_cap / (1 - args.uncertain_weight_cap) if args.uncertain_weight_cap < 1 else float("inf")
    factor = min(1.0, max_mass / uncertain_mass) if uncertain_mass else 1.0
    sample_weights.loc[uncertain] *= factor
    sample_weights /= sample_weights.mean()
    train["sample_weight"] = sample_weights
    weight_audit = {"uncertain_rows": int(uncertain.sum()), "uncertain_share_before_cap": uncertain_mass / (uncertain_mass + trusted_mass),
                    "uncertain_share_after_cap": float(sample_weights[uncertain].sum() / sample_weights.sum()), "scale": factor}

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    best = output / "best.pt"
    if args.resume:
        config_path = output / "run_config.json"
        completed = config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")).get("status") == "complete"
        if not last.is_file() or completed:
            raise ValueError("Resume requires an unfinished run with last.pt. Completed runs have already scored the test set.")
    elif any(p.name.lower() != "console.log" for p in output.iterdir()):
        raise FileExistsError(f"Run folder is not empty: {output}")

    amp = not args.no_amp
    settings = {"manifest_sha256": manifest_hash, "epochs": args.epochs, "patience": args.patience,
                "batch_size": args.batch_size, "image_size": args.image_size, "workers": args.workers,
                "seed": args.seed, "amp": amp, "selection": args.selection, "uncertain_weight_cap": args.uncertain_weight_cap,
                "model": "resnet18", "recipe": "full_v1"}
    if args.cpu_threads:
        settings["cpu_threads"] = args.cpu_threads
    print(f"device={torch.cuda.get_device_name(0)}; amp={amp}; splits={ {s: len(p) for s, p in parts.items()} }", flush=True)
    loaders = {s: DataLoader(FullDataset(p, args.image_size, s == "train"), batch_size=args.batch_size,
                            shuffle=s == "train", num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0) for s, p in parts.items()}
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 5)
    model.cuda()
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 3e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, threshold=0.001, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    train = parts["train"]
    effective = train.groupby("grade").sample_weight.sum().reindex(range(5)).to_numpy(dtype=float)
    weight = np.sqrt(effective.sum() / (5 * effective))
    weight /= np.dot(weight, effective) / effective.sum()
    class_weights = torch.tensor(weight, dtype=torch.float32, device="cuda")
    start_epoch, best_score, best_epoch, stale, history, elapsed_before = 1, -float("inf"), 0, 0, [], 0.0
    training_done, best_state = False, None
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        if checkpoint["settings"] != settings:
            raise ValueError("Resume settings or manifest hash differ from the saved run.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_score, best_epoch, stale = checkpoint["best_score"], checkpoint["best_epoch"], checkpoint["stale"]
        history, elapsed_before = checkpoint["history"], checkpoint["elapsed"]
        training_done, best_state = checkpoint["training_done"], checkpoint["best_model"]
        restore_rng_state(checkpoint["rng"])
        atomic_torch_save({"model_state_dict": best_state, "model_name": "resnet18_dr_five_grade",
                           "best_epoch": best_epoch, "image_size": args.image_size,
                           "preprocessing": "exif_rgb_pad_imagenet", "settings": settings,
                           "validation_selection_score": best_score,
                           "class_mapping": {"0": "no_DR", "1": "mild", "2": "moderate", "3": "severe", "4": "proliferative_DR"}}, best)
        print(f"Resuming after epoch {start_epoch - 1}.", flush=True)

    config = {**settings, "max_hours": args.max_hours, "gpu": torch.cuda.get_device_name(0),
              "manifest": str(args.manifest.resolve()), "class_weights": weight.tolist(), "label_weight_audit": weight_audit,
              "split_counts": {s: len(p) for s, p in parts.items()}, "status": "training"}
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        if training_done or stale >= args.patience:
            break
        epoch_start = time.perf_counter()
        model.train()
        total, seen = 0.0, 0
        for batch, (images, grades, sample_weights) in enumerate(loaders["train"], 1):
            images, grades = images.cuda(non_blocking=True), grades.cuda(non_blocking=True)
            sample_weights = sample_weights.float().cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = (F.cross_entropy(logits, grades, weight=class_weights, reduction="none") * sample_weights).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item() * len(grades)
            seen += len(grades)
            if batch % 1000 == 0 or batch == len(loaders["train"]):
                print(f"epoch {epoch:02d}/{args.epochs} batch {batch:,}/{len(loaders['train']):,} loss={total/seen:.4f}", flush=True)
        val_metrics, _, _ = evaluate(model, loaders["val"], parts["val"], amp)
        score = val_metrics[args.selection]
        if score is None or not math.isfinite(score):
            raise ValueError("The selected validation score is undefined.")
        scheduler.step(score)
        record = {"epoch": epoch, "train_loss": total / seen, "val_mean_source_qwk": val_metrics["mean_source_qwk"],
                  "val_mean_source_accuracy": val_metrics["mean_source_accuracy"],
                  "val_qwk": val_metrics["quadratic_weighted_kappa"], "val_accuracy": val_metrics["accuracy"],
                  "val_macro_f1": val_metrics["macro_f1"], "backbone_lr": optimizer.param_groups[0]["lr"]}
        history.append(record)
        if score > best_score + 0.001:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            atomic_torch_save({"model_state_dict": best_state,
                               "model_name": "resnet18_dr_five_grade", "best_epoch": epoch,
                               "image_size": args.image_size, "preprocessing": "exif_rgb_pad_imagenet",
                               "class_mapping": {"0": "no_DR", "1": "mild", "2": "moderate", "3": "severe", "4": "proliferative_DR"},
                               "settings": settings, "validation_selection_score": score}, best)
        else:
            stale += 1
        elapsed = elapsed_before + time.perf_counter() - started
        epoch_seconds = time.perf_counter() - epoch_start
        training_done = (stale >= args.patience or epoch == args.epochs or
                         bool(args.max_hours and elapsed + epoch_seconds > args.max_hours * 3600))
        write_history(history, output / "training_history.csv")
        atomic_torch_save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "settings": settings,
                           "best_score": best_score, "best_epoch": best_epoch, "stale": stale, "history": history,
                           "best_model": best_state, "training_done": training_done,
                           "elapsed": elapsed, "rng": save_rng_state()}, last)
        print(f"epoch {epoch:02d} val_qwk={record['val_qwk']:.4f} selection_{args.selection}={score:.4f} "
              f"accuracy={record['val_accuracy']:.4f} elapsed={elapsed/3600:.2f}h", flush=True)
        if stale >= args.patience:
            print("Early stopping after validation score stopped improving.", flush=True)
            break
        if args.max_hours and elapsed + epoch_seconds > args.max_hours * 3600:
            print("Stopping at the epoch boundary before the next estimated epoch exceeds the time budget.", flush=True)
            break

    if not best.is_file():
        raise RuntimeError("No best checkpoint was saved.")
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["model_state_dict"])
    for split in ("val", "test"):
        name = "validation" if split == "val" else "test"
        result, pred, probs = evaluate(model, loaders[split], parts[split], amp, keep_probabilities=True)
        (output / f"{name}_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        save_predictions(output / f"{name}_predictions.csv", parts[split], pred, probs)
    config.update({"status": "complete", "best_epoch": best_epoch, "best_selection_score": best_score,
                   "runtime_seconds": elapsed_before + time.perf_counter() - started})
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Finished. Best epoch={best_epoch}; validation {args.selection}={best_score:.4f}; outputs={output}", flush=True)


if __name__ == "__main__":
    main()
