from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import read_manifest
from .dataset import FundusDataset, binary_target
from .input_validation import read_validated_image
from .metrics import compute_metrics
from .model import load_checkpoint


def evaluate_manifest(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    split: str = "external",
    output_path: str | Path | None = None,
    batch_size: int = 4,
    workers: int = 0,
    bootstrap_repetitions: int = 1000,
    confidence: float = 0.95,
) -> dict:
    manifest = read_manifest(manifest_path)
    rows = manifest[manifest["split"] == split].copy()
    if rows.empty:
        raise ValueError(f"No rows use split={split!r}")
    if split == "external" and not set(rows["source"]).issubset({"idrid"}):
        raise ValueError("The external split must contain only IDRiD rows")
    model, info, device, checkpoint = load_checkpoint(checkpoint_path)
    total_rows = len(rows)
    eligible_indices = []
    rejected_rows: dict[object, str] = {}
    rejection_reasons: dict[str, int] = {}
    for index, row in rows.iterrows():
        _, reason = read_validated_image(row["image_path"])
        if reason:
            rejected_rows[index] = reason
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
        else:
            eligible_indices.append(index)
    scored_rows = rows.loc[eligible_indices].copy()
    if scored_rows.empty:
        raise ValueError("No external images passed the basic input checks")
    loader = DataLoader(
        FundusDataset(scored_rows, info["image_size"], augment=False), batch_size=batch_size,
        shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
    )
    scores = []
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            logits = model(images.to(device)).reshape(-1)
            scores.extend(torch.sigmoid(logits).cpu().numpy().astype(float).tolist())
    y_true = np.asarray(binary_target(scored_rows["grade"].tolist()))
    group_values = scored_rows["subject_id"].to_numpy(dtype=str)
    metrics = compute_metrics(
        y_true, np.asarray(scores), info["threshold"],
        groups=group_values if np.all(group_values != "") else None,
        bootstrap_repetitions=bootstrap_repetitions,
        confidence=confidence,
        seed=int(checkpoint.get("seed", 42)),
    )
    metrics.update({
        "status": "complete",
        "dataset": sorted(scored_rows["source"].unique().tolist()),
        "split": split,
        "model_version": info["model_version"],
        "threshold_source": "frozen checkpoint; selected on validation only",
        "n_images_total": int(total_rows),
        "n_scored": int(len(scored_rows)),
        "n_images": int(total_rows),
        "scored": int(len(scored_rows)),
        "rejected": int(total_rows - len(scored_rows)),
        "coverage": float(len(scored_rows) / total_rows),
        "rejected_positive": int(sum(int(row.grade) >= 2 for _, row in rows.loc[~rows.index.isin(eligible_indices)].iterrows())),
        "rejected_negative": int(sum(int(row.grade) < 2 for _, row in rows.loc[~rows.index.isin(eligible_indices)].iterrows())),
        "rejection_reasons": rejection_reasons,
        "research_only": True,
    })
    frame = rows[["image_path", "source", "grade", "subject_id"]].copy()
    frame["status"] = "not_scored"
    frame["reason"] = ""
    frame["score"] = np.nan
    frame["binary_label"] = (frame["grade"] >= 2).astype(int)
    frame.loc[eligible_indices, "status"] = "scored"
    frame.loc[eligible_indices, "score"] = scores
    frame.loc[eligible_indices, "predicted_label"] = (np.asarray(scores) >= info["threshold"]).astype(int)
    for index, reason in rejected_rows.items():
        frame.loc[index, "reason"] = reason
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        frame.to_csv(target.with_name(target.stem + "_predictions.csv"), index=False)
    return metrics
