from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from .data import read_manifest
from .inference import predict_image
from .input_validation import read_validated_image
from .model import load_checkpoint


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9-]+", "-", value).strip("-").lower()
    if not slug:
        raise ValueError("Case ID must include letters or numbers")
    return slug


def export_case(
    manifest_path: str | Path,
    image_path: str | Path,
    checkpoint_path: str | Path,
    case_id: str,
    attribution: str,
    license_name: str,
    benchmark_path: str | Path,
    public_dir: str | Path = "web/public",
) -> Path:
    """Export one verified IDRiD external case and precomputed model result."""
    if "cc by 4.0" not in license_name.casefold():
        raise ValueError("Public case export requires the IDRiD CC BY 4.0 license to be recorded")
    if not attribution.strip():
        raise ValueError("Attribution is required for a public case")
    source_path = Path(image_path).resolve()
    frame = read_manifest(manifest_path)
    matches = frame[frame["image_path"].map(lambda value: str(Path(value).resolve()) == str(source_path))]
    if matches.empty or not ((matches["source"] == "idrid") & (matches["split"] == "external")).any():
        raise ValueError("The selected image must be in the IDRiD external split of the supplied manifest")
    grade = int(matches.iloc[0]["grade"])
    slug = _slug(case_id)
    model, info, device, _ = load_checkpoint(checkpoint_path)
    benchmark_file = Path(benchmark_path)
    if not benchmark_file.is_file():
        raise FileNotFoundError("Run the frozen IDRiD evaluation before exporting public cases")
    benchmark = json.loads(benchmark_file.read_text(encoding="utf-8"))
    if benchmark.get("split") != "external" or benchmark.get("model_version") != info["model_version"]:
        raise ValueError("The benchmark must be an external evaluation of this exact model version")
    prediction_file = benchmark_file.with_name(benchmark_file.stem + "_predictions.csv")
    if not prediction_file.is_file():
        raise FileNotFoundError("The external evaluation predictions file is required to verify this case was scored")
    prediction_rows = pd.read_csv(prediction_file, keep_default_na=False)
    predicted_case = prediction_rows[prediction_rows["image_path"].map(lambda value: str(Path(value).resolve()) == str(source_path))]
    if predicted_case.empty or predicted_case.iloc[0]["status"] != "scored":
        raise ValueError("The selected IDRiD image was rejected or was not part of the frozen external evaluation")
    evaluated_record = predicted_case.iloc[0]
    output_root = Path(public_dir)
    cases_path = output_root / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.exists() else []
    if not isinstance(cases, list):
        raise ValueError(f"{cases_path} must contain a JSON array")
    if any(existing.get("id") == slug for existing in cases if isinstance(existing, dict)):
        raise ValueError(f"Case ID {slug!r} already exists in {cases_path}")
    image, rejection = read_validated_image(source_path)
    if rejection:
        raise ValueError(f"The selected image is rejected by the input policy: {rejection}")
    result = predict_image(image, model, info, device, include_gradcam=True)
    result["score"] = float(evaluated_record["score"])
    result["predicted_label"] = "grade_2_to_4" if int(evaluated_record["predicted_label"]) == 1 else "grade_0_to_1"

    assets_dir = output_root / "cases"
    assets_dir.mkdir(parents=True, exist_ok=True)
    image_path_out = assets_dir / f"{slug}.png"
    overlay_path_out = assets_dir / f"{slug}-gradcam.png"
    if image_path_out.exists() or overlay_path_out.exists():
        raise FileExistsError(f"A public case asset for {slug!r} already exists")
    image.save(image_path_out, format="PNG", optimize=True)
    overlay_data = result.get("overlay_data_url")
    if overlay_data:
        overlay_path_out.write_bytes(base64.b64decode(overlay_data.split(",", 1)[1]))

    cases.append({
        "id": slug,
        "title": f"Case {slug}",
        "image": f"/cases/{slug}.png",
        "overlay": f"/cases/{slug}-gradcam.png" if overlay_data else None,
        "source": "IDRiD",
        "license": license_name,
        "attribution": attribution.strip(),
        "model_version": info["model_version"],
        "score": result["score"],
        "threshold": result["threshold"],
        "predicted_label": result["predicted_label"],
        "reference_grade": grade,
    })
    cases_path.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return cases_path


def sync_public_metadata(
    public_dir: str | Path,
    manifest_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write a public-safe status summary and benchmark JSON without file paths."""
    output_root = Path(public_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    benchmark = None
    external_done = False
    if benchmark_path and Path(benchmark_path).is_file():
        benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
        if checkpoint_path and Path(checkpoint_path).is_file():
            _, checkpoint_info, _, _ = load_checkpoint(checkpoint_path)
            external_done = (
                int(benchmark.get("n_images", 0)) > 0
                and benchmark.get("split") == "external"
                and benchmark.get("model_version") == checkpoint_info["model_version"]
            )
    if external_done:
        public_benchmark = {"status": "complete", **benchmark}
    else:
        public_benchmark = {
            "status": "not_run",
            "message": "Results appear after the model is frozen and evaluated on IDRiD.",
        }
    benchmark_out = output_root / "benchmark.json"
    benchmark_out.write_text(json.dumps(public_benchmark, indent=2, allow_nan=False), encoding="utf-8")

    cases_file = output_root / "cases.json"
    try:
        cases = json.loads(cases_file.read_text(encoding="utf-8")) if cases_file.exists() else []
    except json.JSONDecodeError:
        cases = []
    status = {
        "dataset_registered": bool(manifest_path and Path(manifest_path).is_file()),
        "baseline_trained": bool(checkpoint_path and Path(checkpoint_path).is_file()),
        "external_evaluation": external_done,
        "case_count": len(cases) if isinstance(cases, list) else 0,
        "model_version": benchmark.get("model_version") if external_done else None,
    }
    status_out = output_root / "project-status.json"
    status_out.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status_out, benchmark_out
