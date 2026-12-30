"""Configure one private guarded notebook without uploading or running it."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("A", "B"), required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tag", default="guarded-2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--previous-kernel")
    group.add_argument("--checkpoint-dataset")
    args = parser.parse_args()
    for value in (args.dataset, args.previous_kernel, args.checkpoint_dataset):
        if value and not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", value):
            raise ValueError("Use owner/slug for Kaggle sources.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.owner) or not re.fullmatch(r"[a-z0-9-]+", args.tag):
        raise ValueError("Invalid owner or tag.")
    name, size = args.experiment, {"A": 384, "B": 512}[args.experiment]
    folder = ROOT / "kaggle" / f"scratch_{name.lower()}_guarded"
    notebook = f"retina_scratch_{name}_{size}_guarded.ipynb"
    if not (folder / notebook).exists():
        raise FileNotFoundError(notebook)
    slug = f"retina-scratch-{name.lower()}-{size}-{args.tag}"
    if args.previous_kernel == f"{args.owner}/{slug}":
        raise ValueError("Use a distinct slug for the resumed notebook.")
    info = {"id": f"{args.owner}/{slug}", "title": f"Retina Scratch {name} {size} {args.tag}",
            "code_file": notebook, "language": "python", "kernel_type": "notebook",
            "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [args.dataset],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if args.previous_kernel:
        info["kernel_sources"].append(args.previous_kernel)
    if args.checkpoint_dataset:
        info["dataset_sources"].append(args.checkpoint_dataset)
    (folder / "kernel-metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["id"])


if __name__ == "__main__":
    main()
