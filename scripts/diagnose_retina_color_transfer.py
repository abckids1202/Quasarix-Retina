"""Test one fixed, mild color normalization on a frozen D3 model.

Reference statistics come from D1 train only. FDR and validation are
development diagnostics. No test images or labels are used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import train_retina_d1 as d1
from audit_retina_d5 import ROOT, pq, grouped_partition, score


def pixels(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float32)


def stats(x):
    mask = x.max(2) > 10
    if mask.sum() < 100:
        raise ValueError("Insufficient foreground.")
    return mask, x[mask].mean(0), x[mask].std(0).clip(min=1)


def normalize(x, mean_target, std_target):
    mask, mean, std = stats(x)
    scale = np.clip(std_target / std, .85, 1.15)
    shift = np.clip(mean_target - mean, -15, 15)
    adjusted = (x[mask] - mean) * scale + mean + shift
    out = x.copy()
    out[mask] = .5 * x[mask] + .5 * adjusted
    return np.clip(out, 0, 255).astype(np.float32)


class Images(Dataset):
    def __init__(self, paths, mean, std):
        self.paths, self.mean, self.std = paths, mean, std

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = normalize(pixels(self.paths[i]), self.mean, self.std)
        return torch.from_numpy(x).permute(2, 0, 1).div(127.5).sub(1)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def infer(model, paths, mean, std):
    loader = DataLoader(Images(paths, mean, std), batch_size=8, num_workers=1,
                        shuffle=False, pin_memory=True, timeout=120)
    out = []
    for x in loader:
        logits = model(x.cuda(non_blocking=True)).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite output.")
        out.append(logits.cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("d1", "d4", "audit", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new report path.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    torch.set_num_threads(1)
    if d1.sha(a.checkpoint) != __import__("json").loads((a.audit / "signature.json").read_text())["checkpoints"][1]:
        raise ValueError("Checkpoint differs from the audit baseline.")
    train = [r for r in read_rows(a.d1 / "data/phase6_manifest.csv") if r["split"] == "train"]
    val = [r for r in read_rows(a.d1 / "data/phase6_manifest.csv") if r["split"] == "val"]
    fdr = [r for r in read_rows(a.d4 / "data/phase6_manifest.csv") if r["source_dataset"] == "FDR26_provisional"]
    if (len(train), len(val), len(fdr)) != (56676, 6616, 1740):
        raise ValueError("Unexpected dataset counts.")
    if d1.sha(a.d1 / "data/phase6_manifest.csv") != json.loads((a.audit / "signature.json").read_text())["d1_manifest_sha256"]:
        raise ValueError("D1 manifest differs from the audit.")
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(train), size=1000, replace=False)
    moments = [stats(pixels(a.d1 / "cache" / train[i]["relative_path"]))[1:] for i in chosen]
    mean = np.median(np.stack([v[0] for v in moments]), axis=0)
    std = np.median(np.stack([v[1] for v in moments]), axis=0)
    group_rows = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                               columns=["image_id", "split_group_id"]).to_pylist()
    group_map = {r["image_id"]: r["split_group_id"] for r in group_rows}
    groups = np.array([group_map[Path(r["relative_path"]).stem] for r in val])
    y = np.array([int(r["label"]) for r in val])
    _, check = grouped_partition(y, groups)
    baseline = np.load(a.audit / "logits_b.npz")
    model = d1.ScratchCNN()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"])
    model.cuda().eval()
    val_logits = infer(model, [a.d1 / "cache" / val[i]["relative_path"] for i in check], mean, std)
    fdr_logits = infer(model, [a.d4 / "cache" / r["relative_path"] for r in fdr], mean, std)
    fy = np.array([int(r["label"]) for r in fdr])
    result = {"recipe": "fixed 0.5 blend, per-channel scale clipped [0.85,1.15], mean shift clipped +/-15",
              "reference": "median image moments from 1000 random D1 training images, seed 42",
              "check_original": score(baseline["val"][check], y[check]),
              "check_normalized": score(val_logits, y[check]),
              "fdr_original": score(baseline["fdr"], fy), "fdr_normalized": score(fdr_logits, fy),
              "test_evaluated": False, "limitations": "Development-only diagnostic. FDR is a screened sample "
              "and labels remain provisional. The check partition was used in checkpoint selection."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: result[k][m] for m in ("accuracy", "qwk", "macro_f1")}
                      for k in ("check_original", "check_normalized", "fdr_original", "fdr_normalized")}, indent=2))


if __name__ == "__main__":
    main()
