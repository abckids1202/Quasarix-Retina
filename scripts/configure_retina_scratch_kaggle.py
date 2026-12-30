"""Write private Kaggle notebook metadata without uploading anything."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset", help="Existing private owner/dataset slug")
    parser.add_argument("--resume-a", help="Prior A notebook owner/slug")
    parser.add_argument("--resume-b", help="Prior B notebook owner/slug")
    parser.add_argument("--resume-tag", default="resume-2")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.owner) or args.owner.lower() == "your_kaggle_username":
        raise ValueError("Enter your Kaggle username.")
    dataset = args.dataset or f"{args.owner}/retina-phase6-private"
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", dataset):
        raise ValueError("Dataset must be owner/slug.")
    if not re.fullmatch(r"[a-z0-9-]+", args.resume_tag):
        raise ValueError("Invalid resume tag.")
    for name, size in (("A", 384), ("B", 512)):
        folder = ROOT / "kaggle" / f"scratch_{name.lower()}"
        notebook = f"retina_scratch_{name}_{size}.ipynb"
        if not (folder / notebook).exists():
            raise FileNotFoundError(folder / notebook)
        slug = f"retina-scratch-{name.lower()}-{size}"
        previous = args.resume_a if name == "A" else args.resume_b
        if previous:
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", previous):
                raise ValueError("Previous notebook must be owner/slug.")
            slug += f"-{args.resume_tag}"
            if previous == f"{args.owner}/{slug}":
                raise ValueError("Resume notebook must have a distinct slug.")
        title = f"Retina Scratch {name} {size}" + (f" {args.resume_tag}" if previous else "")
        info = {"id": f"{args.owner}/{slug}", "title": title,
                "code_file": notebook, "language": "python", "kernel_type": "notebook",
                "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [dataset],
                "competition_sources": [], "kernel_sources": [previous] if previous else [], "model_sources": []}
        (folder / "kernel-metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(info["id"])


if __name__ == "__main__":
    main()
