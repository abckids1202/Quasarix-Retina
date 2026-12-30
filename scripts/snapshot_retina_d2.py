"""Freeze the current D1 best checkpoint for an independent D2 trial."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    a = p.parse_args()
    a.destination.mkdir(parents=True, exist_ok=True)
    target = a.destination / "best_qwk.pt"
    report = a.destination / "snapshot.json"
    if target.exists():
        if not report.exists() or json.loads(report.read_text(encoding="utf-8"))["sha256"] != digest(target):
            raise RuntimeError("Existing D2 snapshot is incomplete or changed.")
        print("Using existing frozen D2 initialization.")
        return
    tmp = a.destination / "snapshot.tmp"
    shutil.copyfile(a.source, tmp)
    state = torch.load(tmp, map_location="cpu", weights_only=False)
    if not all(k in state for k in ("model", "epoch", "validation", "signature")):
        raise RuntimeError("Source is not a D1 best checkpoint.")
    info = {"source": str(a.source), "epoch": state["epoch"], "sha256": digest(tmp),
            "validation_accuracy": state["validation"]["accuracy"], "validation_qwk": state["validation"]["qwk"]}
    os.replace(tmp, target)
    report.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
