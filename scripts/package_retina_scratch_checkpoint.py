"""Package the recovered scratch checkpoint for an optional private upload."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    if args.output.exists() or not re.fullmatch(r"[A-Za-z0-9_-]+", args.owner):
        raise ValueError("Use a new output folder and valid Kaggle owner.")
    latest = torch.load(args.source / "latest.pt", map_location="cpu", weights_only=False)
    best = torch.load(args.source / "best_qwk.pt", map_location="cpu", weights_only=False)
    if latest["signature"] != best["signature"] or latest["best_qwk"] != best["validation"]["qwk"]:
        raise ValueError("Checkpoint pair does not match.")
    if latest["best_qwk"] != max(h["val_qwk"] for h in latest["history"]):
        raise ValueError("Best checkpoint does not match history.")
    args.output.mkdir(parents=True)
    for filename in ("latest.pt", "best_qwk.pt"):
        shutil.copy2(args.source / filename, args.output / filename)
    index = {"manifest_sha256": latest["signature"]["manifest_sha256"],
             "runner_sha256": latest["signature"]["runner_sha256"], "completed_epochs": latest["epoch"],
             "seen": latest["seen"], "latest_sha256": digest(args.output / "latest.pt"),
             "best_sha256": digest(args.output / "best_qwk.pt")}
    (args.output / "checkpoint_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    metadata = {"title": "Retina Scratch A 384 Checkpoint", "id": f"{args.owner}/retina-scratch-a-384-checkpoint",
                "subtitle": "Private research checkpoint recovery", "description": "Private recovery checkpoint. Do not redistribute.",
                "licenses": [{"name": "other"}]}
    (args.output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Prepared {args.output} at epoch {latest['epoch'] + 1}, seen {latest['seen']:,}.")


if __name__ == "__main__":
    main()
