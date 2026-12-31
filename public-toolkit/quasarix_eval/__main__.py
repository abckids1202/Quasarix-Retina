import argparse
import json
from pathlib import Path
from .engine import MAX_BYTES, ROLES, report


def main():
    p = argparse.ArgumentParser(description="Evaluate authorized non-identifying score CSVs locally")
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True, help="New JSON file; never overwritten")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--role", choices=ROLES, default="exploratory")
    p.add_argument("--model", default="user supplied")
    p.add_argument("--model-sha256", default=None, help="Optional declared model fingerprint")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--draws", type=int, default=500, help="Group bootstrap draws, 1–5000")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--frozen-threshold", action="store_true", help="Declare the main threshold prespecified")
    args = p.parse_args()
    try:
        if args.input.stat().st_size > MAX_BYTES:
            raise ValueError("CSV exceeds 2 MiB")
        result = report(args.input.read_bytes(), args.threshold, args.role, args.model, args.seed, args.sweep,
                        args.model_sha256, args.frozen_threshold, args.draws)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError) as exc:
        p.exit(2, f"Error: {exc}\n")
    print("Aggregate report saved.")


if __name__ == "__main__":
    main()
