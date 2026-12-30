"""Contrastive pretraining on an explicitly approved TRAIN-ONLY CSV.

CSV columns: image_path, split, ssl_approved, overlap_audit_id.
Approval must follow patient and cross-source duplicate review against the
locked validation/test sets. This program cannot establish that review itself.
"""
import argparse
import csv
import hashlib
import math
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from retina_scratch_import import ScratchCNN


class Views(Dataset):
    def __init__(self, paths, size):
        self.paths = paths
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(), T.RandomRotation(10),
            T.ColorJitter(brightness=.1, contrast=.1, saturation=.05),
            T.ToTensor(), T.Normalize([.5]*3, [.5]*3)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            image = im.convert("RGB")
        return self.transform(image), self.transform(image)


class Contrastive(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ScratchCNN().features
        self.project = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, x):
        x = self.encoder(x)
        x = torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_max_pool2d(x, 1)), 1).flatten(1)
        return F.normalize(self.project(x).float(), dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    if a.batch < 2 or min(a.epochs, a.size) < 1:
        raise ValueError("Invalid training settings.")
    with a.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = []
    for r in rows:
        if r["split"] != "train" or r["ssl_approved"].lower() != "true" or not r["overlap_audit_id"].strip():
            raise ValueError("Every row needs documented train-only approval.")
        path = Path(r["image_path"])
        if not path.is_absolute():
            path = a.manifest.parent / path
        paths.append(path.resolve(strict=True))
    if len(set(paths)) != len(paths) or len(paths) < a.batch:
        raise ValueError("Duplicate paths or insufficient rows.")
    signature = (hashlib.sha256(a.manifest.read_bytes()).hexdigest(), a.batch, a.size, a.epochs)
    a.output.mkdir(parents=True, exist_ok=True)
    latest = a.output / "latest.pt"
    if latest.exists() != a.resume:
        raise ValueError("Use --resume for an existing checkpoint, or a new output directory.")
    torch.manual_seed(42)
    random.seed(42)
    model = Contrastive().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    start = 0
    if a.resume:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Checkpoint configuration differs.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["epoch"]
    for epoch in range(start, a.epochs):
        torch.manual_seed(42 + epoch)
        loader = DataLoader(Views(paths, a.size), batch_size=a.batch, shuffle=True,
                            num_workers=a.workers, drop_last=True, pin_memory=True)
        model.train()
        total = 0.
        for step, (v1, v2) in enumerate(loader):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model(torch.cat((v1, v2)).cuda(non_blocking=True))
            logits = z.float() @ z.float().T / .2
            n = len(v1)
            logits.fill_diagonal_(-1e9)
            targets = (torch.arange(2*n, device="cuda") + n) % (2*n)
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss. Last completed epoch remains saved.")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            if step % 500 == 0:
                print(f"epoch {epoch+1} batch {step}/{len(loader)}", flush=True)
        tmp = latest.with_suffix(".tmp")
        torch.save({"signature": signature, "epoch": epoch+1, "model": model.state_dict(),
                    "optimizer": opt.state_dict(), "scaler": scaler.state_dict()}, tmp)
        os.replace(tmp, latest)
        print(f"epoch {epoch+1} loss={total/len(loader):.4f}", flush=True)
    torch.save(model.encoder.state_dict(), a.output / "encoder.pt")


if __name__ == "__main__":
    main()
