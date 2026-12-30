from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_resnet18(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_checkpoint(path: str | Path, device: torch.device | None = None):
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    model = build_resnet18(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device).eval()
    info = {
        "model_version": checkpoint.get("model_version", checkpoint_path.stem),
        "model_name": checkpoint.get("model_name", "resnet18_binary"),
        "task": "grade_0_to_1_vs_grade_2_to_4",
        "threshold": float(checkpoint["threshold"]),
        "image_size": int(checkpoint["image_size"]),
        "training_sources": checkpoint.get("training_sources", []),
        "research_only": True,
    }
    return model, info, target_device, checkpoint
