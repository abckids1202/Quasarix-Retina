"""Summarize a saved training history without touching test data."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--budget-hours", type=float, default=12)
    p.add_argument("--hours-per-epoch", type=float, default=None)
    a = p.parse_args()
    if a.budget_hours <= 0 or (a.hours_per_epoch is not None and a.hours_per_epoch <= 0):
        p.error("Budgets and epoch duration must be positive.")
    h = json.loads(a.history.read_text(encoding="utf-8-sig"))
    if not h:
        p.error("No completed epochs.")
    best = max(h, key=lambda r: (r["val_qwk"], r["val_macro_f1"]))
    accuracy = max(h, key=lambda r: r["val_accuracy"])
    first = h[0]
    last = h[-1]
    report = {
        "completed_epochs": len(h), "best_qwk_epoch": best["epoch"],
        "best_qwk": best["val_qwk"], "accuracy_at_best_qwk": best["val_accuracy"],
        "best_accuracy": accuracy["val_accuracy"], "best_accuracy_epoch": accuracy["epoch"],
        "first_to_last_accuracy_change_pp": 100 * (last["val_accuracy"] - first["val_accuracy"]),
        "last_qwk": last["val_qwk"], "last_macro_f1": last["val_macro_f1"],
        "budget_hours": a.budget_hours,
        "estimated_full_epochs_in_budget": int(a.budget_hours / a.hours_per_epoch) if a.hours_per_epoch else None,
        "accuracy_forecast": None,
        "note": "History cannot establish a reliable final accuracy forecast. Budget excludes setup and evaluation."
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
