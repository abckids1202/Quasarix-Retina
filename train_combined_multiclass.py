from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class RetinaManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int, train: bool):
        self.frame = frame.reset_index(drop=True)
        ops = [transforms.Resize((image_size, image_size))]
        if train:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops += [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row.grade)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader, device):
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)
            y_true.extend(labels.numpy().astype(int).tolist())
            y_pred.extend(probs.argmax(dim=1).cpu().numpy().astype(int).tolist())
            probabilities.extend(probs.cpu().numpy().astype(float).tolist())
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], weights="quadratic")),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)),
        "balanced_accuracy": float(recall_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)),
        "mean_absolute_grade_error": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))),
        "per_grade_recall": recall_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]).tolist(),
        "n": len(y_true),
    }
    return metrics, y_true, y_pred, probabilities


def atomic_torch_save(payload, path: Path) -> None:
    """Write a checkpoint atomically so interruption preserves the prior one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", prefix=f"{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    )
    temp_path = Path(handle.name)
    handle.close()
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_history(history, path: Path) -> None:
    if not history:
        return
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temp_path, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_signature(args, manifest_sha256: str) -> dict:
    return {
        "manifest_sha256": manifest_sha256,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "workers": args.workers,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "pretrained": not args.no_pretrained,
    }


def save_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate five-grade ResNet-18 from the prepared Diabetes manifest")
    parser.add_argument("--manifest", default=r"C:\Users\charl\Downloads\Diabetes\prepared_for_training\combined_five_grade_manifest.csv")
    parser.add_argument("--output", default=r"C:\Users\charl\Downloads\Diabetes\training_runs\combined_resnet18_15ep")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize random weights instead of ImageNet weights")
    parser.add_argument("--require-cuda", action="store_true", help="Stop instead of accidentally starting a long CPU run")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest completed-epoch checkpoint in --output")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError(
            "CUDA was required, but this Python environment does not have CUDA-enabled PyTorch. "
            "Install the Windows CUDA wheel into the selected venv, then verify torch.cuda.is_available()."
        )
    print(f"device={device}; GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}")

    manifest_path = Path(args.manifest)
    manifest = pd.read_csv(manifest_path)
    required = {"image_path", "grade", "source", "split"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(required - set(manifest.columns))}")
    if not set(manifest.grade.astype(int).unique()).issubset(set(range(5))):
        raise ValueError("Expected DR grades 0, 1, 2, 3, 4")
    for row in manifest.itertuples(index=False):
        if not Path(row.image_path).is_file():
            raise FileNotFoundError(row.image_path)
    train = manifest[manifest.split.eq("train")].copy()
    val = manifest[manifest.split.eq("val")].copy()
    test = manifest[manifest.split.eq("test")].copy()
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Manifest must have nonempty train, val, and test splits")
    if set(train.grade.astype(int)) != set(range(5)) or set(val.grade.astype(int)) != set(range(5)):
        raise ValueError("Training and validation splits must each contain all five grades")

    print(f"rows train={len(train)} val={len(val)} test={len(test)}; epochs={args.epochs}; batch={args.batch_size}; image_size={args.image_size}")
    train_loader = DataLoader(RetinaManifestDataset(train, args.image_size, True), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    val_loader = DataLoader(RetinaManifestDataset(val, args.image_size, False), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    test_loader = DataLoader(RetinaManifestDataset(test, args.image_size, False), batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)

    weights = None if args.no_pretrained else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 5)
    model.to(device)
    counts = Counter(train.grade.astype(int).tolist())
    class_weights = torch.tensor([len(train) / (5 * counts[i]) for i in range(5)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    last_checkpoint_path = output / "last.pt"
    best_checkpoint_path = output / "best.pt"
    history_path = output / "training_history.csv"
    manifest_sha256 = file_sha256(manifest_path)
    signature = checkpoint_signature(args, manifest_sha256)
    if args.resume:
        if not last_checkpoint_path.is_file():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_checkpoint_path}")
    elif any(
        not (entry.is_file() and entry.name.casefold() == "console.log")
        for entry in output.iterdir()
    ):
        raise FileExistsError(
            f"Output folder already contains run artifacts: {output}. Choose a new --output path, or pass --resume to continue it."
        )

    run_config = {
        **vars(args),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "training_sources": sorted(train.source.unique().tolist()),
    }
    run_config_path = output / "run_config.json"
    if not args.resume:
        run_config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    best_qwk = -float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    start_epoch = 1
    elapsed_before = 0.0
    if args.resume:
        checkpoint = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("signature") != signature:
            raise ValueError(
                "Resume settings or manifest differ from the saved run. Keep the same manifest, "
                "seed, epochs, patience, batch size, image size, worker count, learning rate, and pretrained setting."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_qwk = float(checkpoint["best_qwk"])
        best_epoch = int(checkpoint["best_epoch"])
        stale = int(checkpoint["stale"])
        history = list(checkpoint["history"])
        elapsed_before = float(checkpoint.get("elapsed_seconds", 0.0))
        if best_checkpoint_path.is_file():
            best_state = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)["model_state_dict"]
        restore_rng_state(checkpoint["rng_state"])
        write_history(history, history_path)
        print(f"Resuming after completed epoch {start_epoch - 1}; best epoch={best_epoch}, best val QWK={best_qwk:.4f}")

    started = time.perf_counter()
    if stale >= args.patience:
        print("The saved run had already reached early stopping; evaluating its saved best checkpoint.")
    remaining_epochs = range(start_epoch, args.epochs + 1) if stale < args.patience else ()
    for epoch in remaining_epochs:
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_number, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            if batch_number % 1000 == 0 or batch_number == len(train_loader):
                print(f"epoch {epoch:02d}/{args.epochs} batch {batch_number:,}/{len(train_loader):,} loss={total_loss / max(seen, 1):.4f}", flush=True)
        val_metrics, _, _, _ = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": total_loss / max(seen, 1), **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (float, int))}}
        history.append(record)
        print(f"epoch {epoch:02d}/{args.epochs} train_loss={record['train_loss']:.4f} val_qwk={val_metrics['quadratic_weighted_kappa']:.4f} val_acc={val_metrics['accuracy']:.4f}", flush=True)
        if val_metrics["quadratic_weighted_kappa"] > best_qwk:
            best_qwk = val_metrics["quadratic_weighted_kappa"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
            atomic_torch_save({
                "model_name": "resnet18_dr_five_grade",
                "model_state_dict": best_state,
                "class_mapping": {"0": "no_DR", "1": "mild", "2": "moderate", "3": "severe", "4": "proliferative_DR"},
                "image_size": args.image_size,
                "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                "seed": args.seed,
                "best_epoch": best_epoch,
                "training_sources": sorted(train.source.unique().tolist()),
                "training_rows": len(train),
                "class_weights": class_weights.cpu().tolist(),
                "validation_qwk": best_qwk,
                "pretrained_imagenet": not args.no_pretrained,
                "manifest_sha256": manifest_sha256,
            }, best_checkpoint_path)
        else:
            stale += 1
        write_history(history, history_path)
        elapsed_seconds = elapsed_before + (time.perf_counter() - started)
        atomic_torch_save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_qwk": best_qwk,
            "best_epoch": best_epoch,
            "stale": stale,
            "history": history,
            "signature": signature,
            "rng_state": save_rng_state(),
            "elapsed_seconds": elapsed_seconds,
        }, last_checkpoint_path)
        if stale >= args.patience:
            print(f"Early stopping after {stale} epochs without validation QWK improvement.", flush=True)
            break
    if best_state is None:
        if best_checkpoint_path.is_file():
            best_state = torch.load(best_checkpoint_path, map_location="cpu")["model_state_dict"]
        else:
            raise RuntimeError("No best checkpoint was produced")

    model.load_state_dict(best_state)
    model.to(device).eval()
    val_metrics, val_true, val_pred, val_probs = evaluate(model, val_loader, device)
    test_metrics, test_true, test_pred, test_probs = evaluate(model, test_loader, device)
    elapsed = elapsed_before + (time.perf_counter() - started)
    checkpoint_path = output / "best.pt"
    atomic_torch_save({
        "model_name": "resnet18_dr_five_grade",
        "model_state_dict": best_state,
        "class_mapping": {"0": "no_DR", "1": "mild", "2": "moderate", "3": "severe", "4": "proliferative_DR"},
        "image_size": args.image_size,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "seed": args.seed,
        "best_epoch": best_epoch,
        "training_sources": sorted(train.source.unique().tolist()),
        "training_rows": len(train),
        "class_weights": class_weights.cpu().tolist(),
        "validation_qwk": val_metrics["quadratic_weighted_kappa"],
        "pretrained_imagenet": not args.no_pretrained,
        "manifest_sha256": manifest_sha256,
        "runtime_seconds": elapsed,
    }, checkpoint_path)
    (output / "validation_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    run_config.update({
        "best_epoch": best_epoch,
        "best_validation_qwk": val_metrics["quadratic_weighted_kappa"],
        "runtime_seconds": elapsed,
        "training_status": "complete",
    })
    run_config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    write_history(history, history_path)
    for name, frame, truth, pred, probs in [("validation", val, val_true, val_pred, val_probs), ("test", test, test_true, test_pred, test_probs)]:
        result = frame[["image_path", "source", "grade", "split"]].reset_index(drop=True).copy()
        result["predicted_grade"] = pred
        for grade in range(5):
            result[f"p_grade_{grade}"] = [p[grade] for p in probs]
        result.to_csv(output / f"{name}_predictions.csv", index=False)
    print(f"Saved {checkpoint_path}; best epoch={best_epoch}; val QWK={val_metrics['quadratic_weighted_kappa']:.4f}; held-out test QWK={test_metrics['quadratic_weighted_kappa']:.4f}; runtime={elapsed/3600:.2f}h")


if __name__ == "__main__":
    main()
