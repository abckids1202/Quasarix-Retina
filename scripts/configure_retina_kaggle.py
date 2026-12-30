"""Set the Kaggle owner and prepare private kernel metadata. Does not upload."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--kernel-slug", default="retina-phase-6")
    parser.add_argument("--previous-kernel", help="Prior completed notebook output, owner/slug")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.owner) or args.owner.lower() in {"replace-with-kaggle-username", "your_kaggle_username"}:
        raise ValueError("Provide your Kaggle username or organization slug.")
    if not re.fullmatch(r"[a-z0-9-]+", args.kernel_slug):
        raise ValueError("Provide a lowercase notebook slug.")
    if args.previous_kernel and (not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", args.previous_kernel)
                                 or args.previous_kernel == f"{args.owner}/{args.kernel_slug}"):
        raise ValueError("Use a distinct previous notebook slug in owner/slug format.")
    metadata = args.bundle / "dataset-metadata.json"
    data = json.loads(metadata.read_text(encoding="utf-8-sig"))
    data["id"] = f"{args.owner}/retina-phase6-private"
    metadata.write_text(json.dumps(data, indent=2), encoding="utf-8")
    kernel = Path(__file__).resolve().parents[1] / "kaggle"
    info = {"id": f"{args.owner}/{args.kernel_slug}", "title": args.kernel_slug.replace("-", " ").title(), "code_file": "retina_phase6.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "false", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [data["id"]], "competition_sources": [],
            "kernel_sources": [args.previous_kernel] if args.previous_kernel else [], "model_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Configured private dataset {data['id']} and notebook {info['id']}.")


if __name__ == "__main__":
    main()
