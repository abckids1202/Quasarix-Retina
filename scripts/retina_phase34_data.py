"""Shared deterministic image loading for Phase 3/4 benchmarks and training."""

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class StandardizedRetinaDataset(Dataset):
    def __init__(self, rows, image_size=224, training=False, seed=42):
        self.paths = [r["standardized_path"] for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.training = training
        self.seed = seed
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            # Stable by index so a checkpoint resume sees the same augmentation.
            if self.training and ((index * 2654435761 + self.seed * 2246822519) & 0xffffffff) < 0x80000000:
                image = ImageOps.mirror(image)
            return self.transform(image), self.labels[index]


def initialize_worker(_):
    torch.set_num_threads(1)
