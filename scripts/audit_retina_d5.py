"""Out-of-training FDR review and group-separated validation calibration.

No test images are opened. Disagreement is a review signal, never a new label.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_retina_d1 as d1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import pyarrow.parquet as pq


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def score(logits, y):
    pred = logits.argmax(1)
    cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
    support, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    recall = np.divide(tp, support, out=np.zeros(5, dtype=float), where=support != 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(5, dtype=float), where=(support + predicted) != 0)
    distance = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    expected = np.outer(support, predicted) / len(y)
    denom = (expected * distance).sum()
    qwk = 1 - (cm * distance).sum() / denom if denom else 0.
    return {"accuracy": float(tp.sum() / len(y)), "qwk": float(qwk), "macro_f1": float(f1.mean()),
            "recall": recall.tolist(), "confusion_matrix": cm.tolist()}


@torch.inference_mode()
def infer(checkpoint, rows, cache, batch, workers):
    model = d1.ScratchCNN()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    del state
    model = model.cuda().eval()
    dataset = d1.FundusDataset(rows, cache, 384, False, 42, 0)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                        pin_memory=True, timeout=120 if workers else 0)
    out = []
    for i, (x, _, _) in enumerate(loader, 1):
        logits = model(x.cuda(non_blocking=True)).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits.")
        out.append(logits.cpu().numpy())
        if i % 200 == 0:
            print(f"Inference {min(i * batch, len(rows)):,}/{len(rows):,}", flush=True)
    del model
    return np.concatenate(out)


def grouped_partition(labels, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    tune, check = next(splitter.split(np.zeros(len(labels)), labels, groups))
    if set(groups[tune]) & set(groups[check]) or any(len(set(labels[ix])) != 5 for ix in (tune, check)):
        raise ValueError("Invalid calibration/check partition.")
    return tune, check


def fit_offsets(logits, y):
    baseline = score(logits, y)
    best, best_key = np.zeros(5), (baseline["accuracy"], baseline["macro_f1"], baseline["qwk"], 0.)
    for tail in itertools.product((-.4, -.2, 0., .2, .4), repeat=4):
        offset = np.array((0., *tail))
        result = score(logits + offset, y)
        if (result["qwk"] + 1e-12 < baseline["qwk"]
                or result["macro_f1"] + 1e-12 < baseline["macro_f1"]
                or any(result["recall"][g] < baseline["recall"][g] - .01 - 1e-12 for g in (1, 3, 4))):
            continue
        key = (result["accuracy"], result["macro_f1"], result["qwk"], -float(offset @ offset))
        if key > best_key:
            best, best_key = offset, key
    return best


def bootstrap_accuracy_delta(y, a, b, groups, repeats=1000):
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    size = np.bincount(inverse, minlength=n)
    diff = np.bincount(inverse, weights=(b.argmax(1) == y).astype(int) - (a.argmax(1) == y).astype(int), minlength=n)
    rng = np.random.default_rng(42)
    samples = np.empty(repeats)
    for i in range(repeats):
        ix = rng.integers(0, n, size=n)
        samples[i] = diff[ix].sum() / size[ix].sum()
    return np.quantile(samples, [.025, .975]).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d1", type=Path, required=True)
    p.add_argument("--d4", type=Path, required=True)
    p.add_argument("--checkpoint-a", type=Path, required=True)
    p.add_argument("--checkpoint-b", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this audit.")
    if args.batch < 1 or args.workers < 0:
        raise ValueError("Invalid loader settings.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    d1_rows = read_rows(args.d1 / "data/phase6_manifest.csv")
    d4_rows = read_rows(args.d4 / "data/phase6_manifest.csv")
    val = [r for r in d1_rows if r["split"] == "val"]
    fdr = [r for r in d4_rows if r["source_dataset"] == "FDR26_provisional"]
    if len(val) != 6616 or len(fdr) != 1740 or any(r["split"] != "train" for r in fdr):
        raise ValueError("Unexpected frozen dataset counts.")
    if [r for r in d4_rows if r["split"] == "val"] != val:
        raise ValueError("D4 validation differs from D1.")
    manifest_sha = d1.sha(args.d1 / "data/phase6_manifest.csv")
    for ckpt in (args.checkpoint_a, args.checkpoint_b):
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["signature"]["manifest_sha256"] != manifest_sha or state["signature"]["size"] != 384:
            raise ValueError("Checkpoint was not trained on the expected D1 manifest.")
        del state
    phase2 = pq.read_table(ROOT / "artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet",
                           columns=["image_id", "split", "split_group_id"]).to_pylist()
    group_map = {r["image_id"]: r["split_group_id"] for r in phase2 if r["split"] == "val"}
    groups = np.array([group_map[Path(r["relative_path"]).stem] for r in val])
    if any(not g for g in groups):
        raise ValueError("Missing validation split group.")
    y = np.array([int(r["label"]) for r in val])
    fy = np.array([int(r["label"]) for r in fdr])
    signature = {"script_sha256": d1.sha(__file__), "d1_manifest_sha256": manifest_sha,
                 "d4_manifest_sha256": d1.sha(args.d4 / "data/phase6_manifest.csv"),
                 "checkpoints": [d1.sha(args.checkpoint_a), d1.sha(args.checkpoint_b)]}
    sig_path = args.output / "signature.json"
    if sig_path.exists():
        if json.loads(sig_path.read_text(encoding="utf-8")) != signature:
            raise ValueError("Audit inputs changed. Choose a new output directory.")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Nonempty audit directory without signature.")
        write_json(sig_path, signature)
    logits = []
    for name, ckpt in (("a", args.checkpoint_a), ("b", args.checkpoint_b)):
        path = args.output / f"logits_{name}.npz"
        if path.exists():
            data = np.load(path)
            lv, lf = data["val"], data["fdr"]
        else:
            print(f"Scoring validation with model {name.upper()}.", flush=True)
            lv = infer(ckpt, val, args.d1 / "cache", args.batch, args.workers)
            print(f"Scoring FDR review candidates with model {name.upper()}.", flush=True)
            lf = infer(ckpt, fdr, args.d4 / "cache", args.batch, args.workers)
            np.savez(path, val=lv, fdr=lf)
        if lv.shape != (len(val), 5) or lf.shape != (len(fdr), 5):
            raise ValueError("Unexpected saved logits shape.")
        logits.append((lv, lf))
    (av, af), (bv, bf) = logits
    ev, ef = (av + bv) / 2, (af + bf) / 2
    tune, check = grouped_partition(y, groups)
    offset = fit_offsets(ev[tune], y[tune])
    prob = torch.softmax(torch.from_numpy(ef), dim=1).numpy()
    pred = prob.argmax(1)
    confidence = prob.max(1)
    self_prob = prob[np.arange(len(fy)), fy]
    flag = (pred != fy) & (confidence >= .8) & ((confidence - self_prob) >= .35)
    order = np.argsort(-(confidence - self_prob), kind="stable")
    with (args.output / "fdr_review_queue.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "source_label", "model_prediction", "model_confidence",
                         "source_label_probability", "grade_difference", "review_only"])
        for i in order:
            if flag[i]:
                writer.writerow([fdr[i]["relative_path"], fy[i], pred[i], round(float(confidence[i]), 5),
                                 round(float(self_prob[i]), 5), int(pred[i] - fy[i]), "yes"])
    by_source = {}
    source = np.array([r["source_dataset"] for r in val])
    for name in sorted(set(source)):
        ix = check[source[check] == name]
        if len(ix):
            by_source[name] = {"n": len(ix), "baseline_accuracy": score(bv[ix], y[ix])["accuracy"],
                               "adjusted_ensemble_accuracy": score(ev[ix] + offset, y[ix])["accuracy"]}
    report = {"validation_all": {"a": score(av, y), "b": score(bv, y), "ensemble": score(ev, y)},
              "tune_rows": len(tune), "check_rows": len(check), "offsets": offset.tolist(),
              "check": {"b": score(bv[check], y[check]), "ensemble": score(ev[check], y[check]),
                        "adjusted_ensemble": score(ev[check] + offset, y[check])},
              "check_accuracy_delta_95pct_group_bootstrap": bootstrap_accuracy_delta(
                  y[check], bv[check], ev[check] + offset, groups[check]),
              "check_by_source": by_source,
              "fdr_review": {"rows": len(fy), "flagged": int(flag.sum()),
                             "flagged_by_source_grade": dict(Counter(map(str, fy[flag]))),
                             "source_vs_prediction": score(ef, fy),
                             "criteria": "disagreement, confidence >=0.8, probability margin >=0.35"},
              "limitations": "FDR flags are model disagreements, not verified errors. A and B share training data. "
                             "Both checkpoints were selected using full validation, so the check partition is not "
                             "an untouched test. FDR patient IDs are unavailable. No labels changed; test not scored.",
              "test_evaluated": False}
    write_json(args.output / "report.json", report)
    print(json.dumps({"check": report["check"], "fdr_flagged": int(flag.sum()),
                      "offsets": offset.tolist(), "test_evaluated": False}, indent=2), flush=True)


if __name__ == "__main__":
    main()
