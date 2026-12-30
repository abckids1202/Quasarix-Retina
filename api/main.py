from __future__ import annotations

import os
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from retina_bench.input_validation import decode_image_bytes
from retina_bench.inference import predict_image
from retina_bench.model import load_checkpoint

MAX_UPLOAD_BYTES = int(os.environ.get("RETINABENCH_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
MAX_DIMENSION = int(os.environ.get("RETINABENCH_MAX_IMAGE_DIMENSION", 8000))

app = FastAPI(
    title="RetinaBench Research API",
    version="0.1.0",
    description="Local, research-only inference. This API is not for clinical use.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_runtime = None
_runtime_path = None


def _get_runtime():
    global _runtime, _runtime_path
    configured = os.environ.get("RETINABENCH_CHECKPOINT", "").strip()
    if not configured:
        return None
    path = str(Path(configured).expanduser().resolve())
    if _runtime is None or _runtime_path != path:
        _runtime = load_checkpoint(path)
        _runtime_path = path
    return _runtime


@app.get("/api/model-info")
def model_info():
    try:
        runtime = _get_runtime()
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        return {"model_loaded": False, "research_only": True, "message": f"Model could not be loaded: {error}"}
    if runtime is None:
        return {
            "model_loaded": False,
            "research_only": True,
            "task": "grade_0_to_1_vs_grade_2_to_4",
            "message": "No checkpoint configured. Train the baseline and set RETINABENCH_CHECKPOINT.",
        }
    _, info, _, _ = runtime
    return {"model_loaded": True, **info}


@app.get("/api/project-status")
def project_status():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "manifests" / "combined.csv"
    checkpoint_path = os.environ.get("RETINABENCH_CHECKPOINT", "artifacts/runs/baseline/best.pt")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    benchmark = root / "artifacts" / "benchmark-idrid.json"
    cases_file = root / "web" / "public" / "cases.json"
    external_done = False
    model_version = None
    if benchmark.is_file():
        try:
            benchmark_data = json.loads(benchmark.read_text(encoding="utf-8"))
            external_done = benchmark_data.get("split") == "external" and int(benchmark_data.get("n_images", 0)) > 0
            model_version = benchmark_data.get("model_version") if external_done else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    try:
        cases = json.loads(cases_file.read_text(encoding="utf-8")) if cases_file.is_file() else []
    except (OSError, json.JSONDecodeError):
        cases = []
    return {
        "dataset_registered": manifest.is_file(),
        "baseline_trained": checkpoint.is_file(),
        "external_evaluation": external_done,
        "case_count": len(cases) if isinstance(cases, list) else 0,
        "model_version": model_version,
        "research_only": True,
    }


@app.get("/api/benchmark")
def local_benchmark():
    path = Path(__file__).resolve().parents[1] / "artifacts" / "benchmark-idrid.json"
    if not path.is_file():
        return {"status": "not_run", "message": "Results appear after the model is frozen and evaluated on IDRiD."}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "not_run", "message": "The local benchmark report could not be read."}


@app.post("/api/research/predict")
async def research_predict(file: UploadFile = File(...), include_gradcam: bool = Form(False)):
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        return {"status": "not_scored", "reason": "Image exceeds the local upload size limit."}
    image, rejection = decode_image_bytes(payload, max_dimension=MAX_DIMENSION)
    if rejection:
        return {"status": "not_scored", "reason": rejection}

    try:
        runtime = _get_runtime()
    except (FileNotFoundError, KeyError, RuntimeError, ValueError):
        runtime = None
    if runtime is None:
        return {"status": "not_scored", "reason": "No trained checkpoint is configured on this local API."}
    model, info, device, _ = runtime
    return predict_image(image, model, info, device, include_gradcam)
