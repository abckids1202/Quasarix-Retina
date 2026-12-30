"""Read D1 validation history at one- or two-epoch review intervals."""
import argparse
import json
import time
from pathlib import Path


def read_history(run):
    path = run / "history.json"
    if not path.exists():
        return []
    # The trainer writes history after completing validation. Retry if a read
    # happens while the file is being replaced or written.
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def report(rows):
    for row in rows:
        accuracy = 100 * row["val_accuracy"]
        print(f"Epoch {row['epoch']}: validation accuracy={accuracy:.2f}% "
              f"QWK={row['val_qwk']:.4f} macro F1={100 * row['val_macro_f1']:.2f}%", flush=True)
    if rows:
        best = max(rows, key=lambda r: (r["val_qwk"], r["val_macro_f1"]))
        reached = any(r["val_accuracy"] >= 0.90 for r in rows)
        print(f"Review: best QWK in displayed epochs={best['val_qwk']:.4f} "
              f"(epoch {best['epoch']}); 90% validation accuracy "
              f"{'reached' if reached else 'not reached'}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--every", type=int, choices=(1, 2), default=2)
    parser.add_argument("--watch", action="store_true", help="Wait for new epochs; Ctrl+C stops only this watcher.")
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error("Run directory does not exist.")
    history = read_history(args.run)
    while history is None:
        time.sleep(1)
        history = read_history(args.run)
    report(history[-args.every:])
    if not args.watch:
        if not history:
            print("No completed validation epochs yet.")
        return
    started_ns = time.time_ns()
    status_path = args.run / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8-sig"))
            if status.get("status") == "completed":
                print("Run already completed.")
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    seen = len(history)
    print(f"Watching for {args.every} new completed epoch(s) per review. Training continues independently.", flush=True)
    try:
        while True:
            time.sleep(15)
            history = read_history(args.run)
            if history is None:
                continue
            if len(history) < seen:
                print("History was reset. Restart the watcher for the new run.", flush=True)
                return
            while len(history) - seen >= args.every:
                report(history[seen:seen + args.every])
                seen += args.every
            if status_path.exists() and status_path.stat().st_mtime_ns >= started_ns:
                try:
                    status = json.loads(status_path.read_text(encoding="utf-8-sig"))
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
                if status.get("status") in ("completed", "paused"):
                    report(history[seen:])
                    print(f"Run status: {status['status']}", flush=True)
                    return
    except KeyboardInterrupt:
        print("Watcher stopped. Training was not changed.")


if __name__ == "__main__":
    main()
