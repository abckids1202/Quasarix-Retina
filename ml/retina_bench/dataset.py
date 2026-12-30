from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def binary_target(grades) -> list[int]:
    return [int(int(grade) >= 2) for grade in grades]


def image_transform(image_size: int, augment: bool = False):
    operations = [transforms.Resize((image_size, image_size))]
    if augment:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return transforms.Compose(operations)


class FundusDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int, augment: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.transform = image_transform(image_size, augment)
        self.targets = binary_target(self.frame["grade"].tolist())

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(Path(row.image_path)) as source:
            image = source.convert("RGB")
        return self.transform(image), torch.tensor(self.targets[index], dtype=torch.float32)
