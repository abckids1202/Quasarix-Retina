"""Compare completed D3/D4 validation reports without running inference."""
import argparse
import json
from pathlib import Path

from audit_new_retina_sources import digest


def load_run(root):
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "completed" or status.get("test_evaluated") is not False:
        raise ValueError("Expected a completed validation-only run.")
    result = json.loads((root / "validation_epoch_001.json").read_text(encoding="utf-8"))
    return result, digest(root / "best_qwk.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--d4", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new report path.")
    baseline, baseline_sha = load_run(a.baseline)
    d4, d4_sha = load_run(a.d4)
    for grade in map(str, range(5)):
        if baseline["per_class"][grade]["support"] != d4["per_class"][grade]["support"]:
            raise ValueError("Validation grade support differs.")
    keys = ("accuracy", "qwk", "macro_f1")
    result = {
        "baseline": {k: baseline[k] for k in keys},
        "d4": {k: d4[k] for k in keys},
        "delta_d4_minus_baseline": {k: d4[k] - baseline[k] for k in keys},
        "recall_by_grade": {g: {"baseline": baseline["per_class"][g]["recall"],
                                  "d4": d4["per_class"][g]["recall"]} for g in map(str, range(5))},
        "d4_confusion_matrix": d4["confusion_matrix"],
        "checkpoint_sha256": {"baseline": baseline_sha, "d4": d4_sha},
        "test_evaluated": False,
        "limitations": "Single exploratory epoch. Equal class support alone does not prove identical examples. "
                       "D4 has more optimizer steps; validation has been reused.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
