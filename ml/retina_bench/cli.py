from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

from .data import audit_manifest, merge_manifests, prepare_aptos, prepare_idrid, save_json, split_source
from .evaluation import evaluate_manifest
from .inference import predict_image
from .model import load_checkpoint
from .publishing import export_case, sync_public_metadata
from .train import train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retinabench", description="Research-only retinal image classification tools")
    commands = parser.add_subparsers(dest="command", required=True)

    aptos = commands.add_parser("prepare-aptos", help="Create an APTOS manifest without copying images")
    aptos.add_argument("--labels", required=True)
    aptos.add_argument("--images", required=True)
    aptos.add_argument("--output", required=True)

    idrid = commands.add_parser("prepare-idrid", help="Combine IDRiD grading partitions as external data")
    idrid.add_argument("--train-labels", required=True)
    idrid.add_argument("--train-images", required=True)
    idrid.add_argument("--test-labels", required=True)
    idrid.add_argument("--test-images", required=True)
    idrid.add_argument("--output", required=True)

    split = commands.add_parser("split", help="Create a stratified train/validation split for one source")
    split.add_argument("--manifest", required=True)
    split.add_argument("--source", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--val-fraction", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)

    merge = commands.add_parser("merge", help="Merge local manifests")
    merge.add_argument("--manifests", nargs="+", required=True)
    merge.add_argument("--output", required=True)

    audit = commands.add_parser("audit", help="Check image readability, duplicates, split leakage, and class counts")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--report", required=True)

    train = commands.add_parser("train", help="Train the ResNet-18 baseline on train rows only")
    train.add_argument("--manifest", required=True)
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--run-dir", required=True)
    train.add_argument("--train-fraction", type=float, default=1.0)

    evaluate = commands.add_parser("evaluate", help="Evaluate a frozen checkpoint on one manifest split")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", default="external")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--workers", type=int, default=0)
    evaluate.add_argument("--bootstrap-repetitions", type=int, default=1000)
    evaluate.add_argument("--confidence", type=float, default=0.95)

    predict = commands.add_parser("predict", help="Score one permitted local image with a trained checkpoint")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--image", required=True)
    predict.add_argument("--gradcam", action="store_true")
    predict.add_argument("--output", help="Optional path for the Grad-CAM PNG")

    case = commands.add_parser("export-case", help="Add one evaluated IDRiD case to the rights-cleared public gallery")
    case.add_argument("--manifest", required=True)
    case.add_argument("--image", required=True)
    case.add_argument("--checkpoint", required=True)
    case.add_argument("--case-id", required=True)
    case.add_argument("--license", required=True)
    case.add_argument("--attribution", required=True)
    case.add_argument("--benchmark", default="artifacts/benchmark-idrid.json")
    case.add_argument("--public-dir", default="web/public")

    publish = commands.add_parser("sync-site", help="Copy benchmark summary and update public-safe project status")
    publish.add_argument("--public-dir", default="web/public")
    publish.add_argument("--manifest", default="data/manifests/combined.csv")
    publish.add_argument("--checkpoint", default="artifacts/runs/baseline/best.pt")
    publish.add_argument("--benchmark", default="artifacts/benchmark-idrid.json")

    curve = commands.add_parser("learning-curve", help="Plot validation metrics from training-fraction runs")
    curve.add_argument("--runs", nargs="+", required=True, help="Run directories containing validation_metrics.json")
    curve.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-aptos":
        output = prepare_aptos(args.labels, args.images, args.output)
        print(f"Created {output}")
    elif args.command == "prepare-idrid":
        output = prepare_idrid(args.train_labels, args.train_images, args.test_labels, args.test_images, args.output)
        print(f"Created {output}")
    elif args.command == "split":
        output = split_source(args.manifest, args.source, args.output, args.val_fraction, args.seed)
        print(f"Created {output}")
    elif args.command == "merge":
        output = merge_manifests(args.manifests, args.output)
        print(f"Created {output}")
    elif args.command == "audit":
        report = audit_manifest(args.manifest)
        path = save_json(report, args.report)
        print(json.dumps({"passed": report["passed"], "rows": report["rows"], "report": str(path)}, indent=2))
        return 0 if report["passed"] else 2
    elif args.command == "train":
        train_model(args.manifest, args.config, args.run_dir, args.train_fraction)
    elif args.command == "evaluate":
        metrics = evaluate_manifest(
            args.manifest, args.checkpoint, args.split, args.output, args.batch_size,
            args.workers, args.bootstrap_repetitions, args.confidence,
        )
        print(json.dumps(metrics, indent=2, allow_nan=False))
    elif args.command == "predict":
        image_path = Path(args.image)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        model, info, device, _ = load_checkpoint(args.checkpoint)
        result = predict_image(image, model, info, device, args.gradcam)
        if args.gradcam and args.output and result["overlay_data_url"]:
            import base64

            payload = result["overlay_data_url"].split(",", 1)[1]
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(base64.b64decode(payload))
            result["overlay_file"] = str(output_path)
            result.pop("overlay_data_url", None)
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "export-case":
        output = export_case(args.manifest, args.image, args.checkpoint, args.case_id, args.attribution, args.license, args.benchmark, args.public_dir)
        print(f"Updated {output}")
    elif args.command == "sync-site":
        status_path, benchmark_path = sync_public_metadata(args.public_dir, args.manifest, args.checkpoint, args.benchmark)
        print(json.dumps({"project_status": str(status_path), "benchmark": str(benchmark_path)}, indent=2))
    elif args.command == "learning-curve":
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        points = []
        for run in args.runs:
            metrics_path = Path(run) / "validation_metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            points.append((int(metrics["training_sample_count"]), metrics))
        points.sort(key=lambda item: item[0])
        figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for metric in ("sensitivity", "specificity", "auroc", "auprc"):
            values = [item[1].get(metric) for item in points]
            if all(value is not None for value in values):
                axis.plot([item[0] for item in points], values, marker="o", label=metric.upper())
        axis.set_xlabel("Training images")
        axis.set_ylabel("Validation metric")
        axis.set_ylim(0, 1)
        axis.set_title("RetinaBench validation learning curve")
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        axis.legend(frameon=False)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=180)
        plt.close(figure)
        print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
