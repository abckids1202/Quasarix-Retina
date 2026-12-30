"""Export only aggregate D6 development evidence to the private Android bundle."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = "996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431"
MANIFEST = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--audit-summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raw = a.metrics.read_bytes()
    m = json.loads(raw)
    if (m["checkpoint_sha256"] != CHECKPOINT or m["manifest_sha256"] != MANIFEST
            or m["split"] != "val" or m["test_evaluated"] or m["threshold"] != .5):
        raise ValueError("Expected pinned D6 development metrics.")
    c = m["confusion"]
    if sum(c.values()) != m["n"] or abs((c["tp"]+c["tn"])/m["n"]-m["accuracy"]) > 1e-10:
        raise ValueError("Inconsistent evidence counts.")
    evidence = {k: m[k] for k in ("n", "threshold", "accuracy", "sensitivity", "specificity",
        "balanced_accuracy", "roc_auc", "confusion", "split", "test_evaluated", "checkpoint_sha256", "manifest_sha256")}
    evidence["grade1"] = {"n": m["by_grade"]["1"]["n"], "fp": m["by_grade"]["1"]["confusion"]["fp"]}
    evidence["grade2"] = {"n": m["by_grade"]["2"]["n"], "tp": m["by_grade"]["2"]["confusion"]["tp"]}
    evidence["source_metrics_sha256"] = hashlib.sha256(raw).hexdigest()
    audit_raw = a.audit_summary.read_bytes()
    audit = json.loads(audit_raw)
    if audit["manifest_sha256"] != MANIFEST or audit["test_evaluated"]:
        raise ValueError("Unexpected overlap audit.")
    evidence["overlap_audit"] = {"linked_development_rows": audit["unique_linked_mmrdr_development_rows"],
        "audit_sha256": hashlib.sha256(audit_raw).hexdigest()}
    a.output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("Exported aggregate development evidence.")

if __name__ == "__main__":
    main()
