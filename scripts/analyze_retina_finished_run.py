"""Review a pasted Phase 6 notebook log without re-evaluating any images."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.log.read_bytes()
    text = raw.decode("utf-8-sig")
    marker = "final_test_report.json "
    offset = text.find(marker)
    if offset < 0:
        raise ValueError("Final report marker not found.")
    report, _ = json.JSONDecoder().raw_decode(text[offset + len(marker):].lstrip())
    if report.get("status") != "completed" or report.get("test_evaluations") != 1:
        raise ValueError("Expected a completed, single-evaluation report.")
    test = report["test"]
    matrix = test["confusion_matrix"]
    if len(matrix) != 5 or any(len(row) != 5 for row in matrix):
        raise ValueError("Expected a 5x5 confusion matrix.")
    n = sum(map(sum, matrix))
    accuracy = sum(matrix[i][i] for i in range(5)) / n
    if n != test["n"] or abs(accuracy - test["accuracy"]) > 1e-8:
        raise ValueError("Reported accuracy does not match the confusion matrix.")
    epochs = [{"epoch": int(e), "qwk": float(q), "macro_f1": float(f)}
              for e, q, f in re.findall(r"epoch (\d+) qwk=([\d.]+) macro_f1=([\d.]+)", text)]
    result = {"source_log_sha256": hashlib.sha256(raw).hexdigest(), "selected_epoch": report["selected_epoch"],
              "checkpoint_sha256": report["checkpoint_sha256"], "test_evaluations": 1,
              "test_metrics_as_reported": test, "accuracy_reconciled": accuracy,
              "logged_final_validation_epochs": epochs, "note": "Review of supplied results only. No model evaluation performed."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Reviewed {n:,} reported test predictions; accuracy {accuracy:.4%}.")


if __name__ == "__main__":
    main()
