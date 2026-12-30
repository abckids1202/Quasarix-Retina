"""Shared ordinal objective and augmentation for Phase 5."""

import random

import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


def ordinal_objective(logits, labels, weights, ordinal_weight=0.5):
    logits = logits.float()
    ce = F.cross_entropy(logits, labels, label_smoothing=0.05, reduction="none")
    # Compute cumulative log-odds directly for numerical stability.
    cumulative_logits = torch.stack([
        torch.logsumexp(logits[:, k + 1:], dim=1) - torch.logsumexp(logits[:, :k + 1], dim=1)
        for k in range(4)], dim=1)
    thresholds = torch.arange(4, device=labels.device)
    targets = (labels[:, None] > thresholds).float()
    ordinal = F.binary_cross_entropy_with_logits(cumulative_logits, targets, reduction="none").mean(1)
    return ((ce + ordinal_weight * ordinal) * weights[labels]).mean()


class Phase5Dataset(Dataset):
    def __init__(self, rows, size=224, training=False, seed=42, epoch=0):
        self.paths = [r["standardized_path"] for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.size, self.training, self.seed, self.epoch = size, training, seed, epoch
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            if self.training:
                # Per-image, per-epoch randomness makes mid-epoch resume reproducible.
                rng = random.Random((self.seed << 48) ^ (self.epoch << 32) ^ index)
                if rng.random() < .5:
                    image = ImageOps.mirror(image)
                if rng.random() < .5:
                    image = ImageOps.flip(image)
                image = image.rotate(rng.uniform(-180, 180), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
                image = ImageEnhance.Brightness(image).enhance(rng.uniform(.92, 1.08))
                image = ImageEnhance.Contrast(image).enhance(rng.uniform(.92, 1.08))
                image = ImageEnhance.Color(image).enhance(rng.uniform(.95, 1.05))
            return self.to_tensor(image), self.labels[index]
