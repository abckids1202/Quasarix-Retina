"""Repair the first epoch's non-finite FP16 validation report in FP32.

Only applicable to the interrupted initial run before any held-out test access.
Original checkpoints are backed up before replacement.
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import numpy as np
import pyarrow.parquet as pq
import torch
from torchvision import models

from train_retina_phase5 import evaluate, make_loader, save_checkpoint, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    if (run / "test_started.json").exists() or (run / "training_complete.json").exists() or (args.report_dir / "final_test_report.json").exists():
        raise RuntimeError("Refusing repair after training completion or test access.")
    latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    best = torch.load(run / "best_qwk.pt", map_location="cpu", weights_only=False)
    if latest["epoch"] != 1 or latest["seen"] != 0 or len(latest["history"]) != 1 or best["epoch"] != 1:
        raise RuntimeError("Repair applies only to the interrupted first epoch.")
    if math.isfinite(latest["history"][0]["val_loss"]):
        raise RuntimeError("Validation loss is already finite.")
    sig = latest["signature"]
    rows = pq.read_table(args.report_dir / "phase5_manifest.parquet").to_pylist()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    counts = np.bincount([r["label"] for r in train], minlength=5)
    w = np.sqrt(len(train) / (5 * counts))
    w /= np.average(w, weights=counts)
    weights = torch.tensor(w, dtype=torch.float32, device="cuda")
    model = models.resnet18(weights=None, num_classes=5).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(best["model"])
    cfg = SimpleNamespace(image_size=sig["image_size"], seed=sig["seed"], batch=sig["batch"], workers=sig["workers"])
    metrics = evaluate(model, make_loader(val, cfg), weights, diagnose_amp=True)
    for name in ("latest.pt", "best_qwk.pt"):
        backup = run / (name + ".pre-fp32-validation")
        if backup.exists():
            raise FileExistsError(backup)
        shutil.copy2(run / name, backup)
    sig["evaluation_precision"] = "float32"
    best["signature"] = sig
    best["validation"] = metrics
    qwk, f1 = metrics["qwk"], metrics["macro_f1"]
    latest["signature"] = sig
    latest["history"][0].update({"val_qwk": qwk, "val_macro_f1": f1, "val_accuracy": metrics["accuracy"],
                                "val_loss": metrics["loss"], "monitor": .7 * qwk + .3 * f1})
    latest.update({"best_qwk": qwk, "best_f1": f1, "best_monitor": .7 * qwk + .3 * f1, "stale": 0})
    save_checkpoint(run / "best_qwk.pt", best)
    save_checkpoint(run / "latest.pt", latest)
    write_json(args.report_dir / "training_history.json", latest["history"])
    write_json(args.report_dir / "epoch1_validation_repair.json", {"status": "passed", "evaluation_precision": "float32",
               "fp16_nonfinite_batches": metrics["fp16_nonfinite_batches"], "validation": metrics,
               "test_evaluated": False, "original_checkpoints_preserved": True})
    print(json.dumps({"status": "passed", "qwk": qwk, "macro_f1": f1, "loss": metrics["loss"],
                      "fp16_nonfinite_batches": metrics["fp16_nonfinite_batches"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
