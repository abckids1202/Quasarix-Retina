from __future__ import annotations

import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from .data import read_manifest
from .dataset import FundusDataset, binary_target
from .metrics import compute_metrics, select_youden_threshold
from .model import build_resnet18


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _evaluate_loss_and_scores(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    labels, scores = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images).reshape(-1)
            loss = criterion(logits, targets)
            probabilities = torch.sigmoid(logits)
            total_loss += float(loss.item()) * len(targets)
            total += len(targets)
            labels.extend(targets.cpu().numpy().astype(int).tolist())
            scores.extend(probabilities.cpu().numpy().astype(float).tolist())
    return total_loss / max(total, 1), np.asarray(labels), np.asarray(scores)


def _fractional_training_rows(rows: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0.1 <= fraction <= 1.0:
        raise ValueError("train_fraction must be between 0.1 and 1.0")
    if fraction == 1.0:
        return rows.copy()
    targets = np.asarray(binary_target(rows["grade"].tolist()))
    subject_ids = rows["subject_id"].to_numpy(dtype=str)
    if np.any(subject_ids != ""):
        group_keys = np.asarray([
            value if value else f"__unidentified_row_{index}" for index, value in enumerate(subject_ids)
        ])
        group_frame = pd.DataFrame({"group": group_keys, "target": targets}).groupby("group", as_index=False)["target"].max()
        if group_frame["target"].value_counts().min() < 2:
            raise ValueError("Need at least two patient groups per class for a grouped learning-curve subset")
        selected_groups, _ = train_test_split(
            group_frame["group"].to_numpy(), train_size=fraction, random_state=seed,
            stratify=group_frame["target"].to_numpy(),
        )
        selected = rows.loc[np.isin(group_keys, selected_groups)]
    else:
        if np.bincount(targets).min() < 2:
            raise ValueError("Need at least two examples per class for a stratified learning-curve subset")
        selected_indices, _ = train_test_split(
            np.arange(len(rows)), train_size=fraction, random_state=seed, stratify=targets,
        )
        selected = rows.iloc[selected_indices]
    if len(np.unique(binary_target(selected["grade"].tolist()))) != 2:
        raise ValueError("Selected training fraction must contain both classes")
    return selected.copy()


def train_model(manifest_path: str | Path, config_path: str | Path, run_dir: str | Path, train_fraction: float = 1.0) -> Path:
    config = _load_config(config_path)
    data_config = config["data"]
    train_config = config["training"]
    threshold_rule = str(train_config.get("threshold_selection", "youden_j")).lower()
    if threshold_rule != "youden_j":
        raise ValueError("Only threshold_selection: youden_j is implemented")
    seed = int(train_config["seed"])
    _seed_everything(seed)
    manifest = read_manifest(manifest_path)
    train_rows = manifest[manifest["split"] == "train"].copy()
    val_rows = manifest[manifest["split"] == "val"].copy()
    if train_rows.empty or val_rows.empty:
        raise ValueError("Manifest must contain both train and val rows; external rows are never used for training")
    train_targets = np.asarray(binary_target(train_rows["grade"].tolist()))
    val_targets = np.asarray(binary_target(val_rows["grade"].tolist()))
    if len(np.unique(train_targets)) != 2 or len(np.unique(val_targets)) != 2:
        raise ValueError("Train and validation splits must each contain both binary classes")
    full_train_count = len(train_rows)
    train_rows = _fractional_training_rows(train_rows, train_fraction, seed)
    train_targets = np.asarray(binary_target(train_rows["grade"].tolist()))

    batch_size = int(data_config["batch_size"])
    image_size = int(data_config["image_size"])
    workers = int(data_config.get("num_workers", 0))
    train_loader = DataLoader(
        FundusDataset(train_rows, image_size, augment=True), batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        FundusDataset(val_rows, image_size, augment=False), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(pretrained=bool(train_config.get("pretrained", True))).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    positives = int(train_targets.sum())
    negatives = int(len(train_targets) - positives)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives], device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_config["learning_rate"]), weight_decay=float(train_config["weight_decay"])
    )
    max_epochs = int(train_config["epochs"])
    patience = int(train_config["patience"])
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    started_at = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_total = 0.0
        seen = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).reshape(-1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_total += float(loss.item()) * len(targets)
            seen += len(targets)
        val_loss, _, _ = _evaluate_loss_and_scores(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train_loss": train_total / max(seen, 1), "val_loss": val_loss}
        history.append(record)
        print(f"epoch {epoch:02d}/{max_epochs} train_loss={record['train_loss']:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()
    val_loss, y_true, scores = _evaluate_loss_and_scores(model, val_loader, criterion, device)
    threshold = select_youden_threshold(y_true, scores)
    groups = val_rows["subject_id"].to_numpy(dtype=str)
    val_metrics = compute_metrics(
        y_true, scores, threshold,
        groups=groups if np.all(groups != "") else None,
        bootstrap_repetitions=int(config["evaluation"]["bootstrap_repetitions"]),
        confidence=float(config["evaluation"]["confidence_level"]), seed=seed,
    )
    val_metrics["loss"] = float(val_loss)
    val_metrics["threshold_selection"] = threshold_rule
    val_metrics["selected_epoch"] = best_epoch
    val_metrics["training_sample_count"] = int(len(train_rows))
    val_metrics["training_sample_fraction"] = float(len(train_rows) / full_train_count)
    elapsed_seconds = time.perf_counter() - started_at
    peak_gpu_memory_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else None
    val_metrics["training_runtime_seconds"] = float(elapsed_seconds)
    val_metrics["peak_gpu_memory_mb"] = peak_gpu_memory_mb

    majority_score = float(train_targets.mean() >= 0.5)
    baseline_metrics = compute_metrics(
        y_true, np.full(len(y_true), majority_score), 0.5,
        groups=groups if np.all(groups != "") else None,
        bootstrap_repetitions=int(config["evaluation"]["bootstrap_repetitions"]),
        confidence=float(config["evaluation"]["confidence_level"]), seed=seed,
    )
    val_metrics["majority_class_baseline"] = baseline_metrics

    output_dir = Path(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_version = "retinabench-resnet18-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    training_sources = sorted(train_rows["source"].unique().tolist())
    checkpoint = {
        "checkpoint_schema": 1,
        "model_version": model_version,
        "model_name": "resnet18_binary",
        "model_state_dict": best_state,
        "image_size": image_size,
        "threshold": threshold,
        "class_mapping": {"grade_0_to_1": 0, "grade_2_to_4": 1},
        "training_sources": training_sources,
        "seed": seed,
        "training_sample_count": int(len(train_rows)),
        "training_sample_fraction": float(len(train_rows) / full_train_count),
        "training_runtime_seconds": float(elapsed_seconds),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "best_epoch": best_epoch,
        "config": config,
        "validation_metrics": val_metrics,
    }
    checkpoint_path = output_dir / "best.pt"
    torch.save(checkpoint, checkpoint_path)
    (output_dir / "validation_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)
    prediction_frame = val_rows[["image_path", "source", "grade", "subject_id"]].copy()
    prediction_frame["binary_label"] = y_true
    prediction_frame["score"] = scores
    prediction_frame.to_csv(output_dir / "validation_predictions.csv", index=False)
    print(f"Saved {checkpoint_path} (selected epoch {best_epoch}, threshold {threshold:.4f})")
    return checkpoint_path
