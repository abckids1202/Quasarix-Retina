"""Compare a completed D5 or D6 trial against frozen D3 B on validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_retina_d1 as d1
from audit_retina_d5 import ROOT, pq, read_rows, infer, score, bootstrap_accuracy_delta, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("d1", "audit", "run", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--trial", choices=("WCE", "SWCE"), default="WCE")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new comparison report.")
    status = json.loads((a.run / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "completed" or status.get("test_evaluated") is not False:
        raise ValueError("D5 run is not complete and validation-only.")
    checkpoint = a.run / "best_qwk.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    signature = state["signature"]
    manifest_sha = d1.sha(a.d1 / "data/phase6_manifest.csv")
    if signature["trial"] != a.trial or signature["manifest_sha256"] != manifest_sha:
        raise ValueError("Unexpected D5 signature.")
    audit_sig = json.loads((a.audit / "signature.json").read_text(encoding="utf-8"))
    if audit_sig["d1_manifest_sha256"] != manifest_sha:
        raise ValueError("Baseline manifest mismatch.")
    val = [r for r in read_rows(a.d1 / "data/phase6_manifest.csv") if r["split"] == "val"]
    if len(val) != 6616:
        raise ValueError("Unexpected validation count.")
    group_rows = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                               columns=["image_id", "split_group_id"]).to_pylist()
    lookup = {r["image_id"]: r["split_group_id"] for r in group_rows}
    groups = np.array([lookup[Path(r["relative_path"]).stem] for r in val])
    y = np.array([int(r["label"]) for r in val])
    baseline = np.load(a.audit / "logits_b.npz")["val"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    del state
    torch.set_num_threads(1)
    trial = infer(checkpoint, val, a.d1 / "cache", 8, 1)
    before, after = score(baseline, y), score(trial, y)
    source = np.array([r["source_dataset"] for r in val])
    by_source = {s: {"n": int((source == s).sum()),
                     "baseline_accuracy": score(baseline[source == s], y[source == s])["accuracy"],
                     ("d5_accuracy" if a.trial == "WCE" else "d6_accuracy"): score(
                         trial[source == s], y[source == s])["accuracy"]}
                 for s in sorted(set(source))}
    result = {"baseline": before, ("d5" if a.trial == "WCE" else "d6"): after,
              "delta": {k: after[k] - before[k] for k in ("accuracy", "qwk", "macro_f1")},
              "accuracy_delta_95pct_group_bootstrap": bootstrap_accuracy_delta(y, baseline, trial, groups),
              "by_source": by_source, "checkpoint_sha256": d1.sha(checkpoint),
              "limitations": "One training seed and reused validation. Group IDs are incomplete for patients. "
                             "No held-out test inference.", "test_evaluated": False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, result)
    print(json.dumps({k: result[k] for k in ("delta", "accuracy_delta_95pct_group_bootstrap", "checkpoint_sha256")}, indent=2))


if __name__ == "__main__":
    main()
