from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from .dataset import image_transform


def _overlay_png(image: Image.Image, activation: torch.Tensor) -> str:
    heat = activation.detach().squeeze().cpu().numpy().astype(np.float32)
    heat = np.maximum(heat, 0)
    heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
    heat_image = Image.fromarray(np.uint8(heat * 255)).resize(image.size, Image.Resampling.BILINEAR)
    values = np.asarray(heat_image).astype(np.float32) / 255
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    colored = np.stack([red, green, blue], axis=-1) * 255
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    blended = np.uint8(np.clip(base * 0.58 + colored * 0.42, 0, 255))
    output = BytesIO()
    Image.fromarray(blended).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def predict_image(image: Image.Image, model, info: dict, device: torch.device, include_gradcam: bool = False) -> dict:
    image = image.convert("RGB")
    tensor = image_transform(info["image_size"])(image).unsqueeze(0).to(device)
    overlay = None
    if include_gradcam:
        activations: dict[str, torch.Tensor] = {}
        gradients: dict[str, torch.Tensor] = {}

        def capture(_module, _inputs, output):
            activations["value"] = output
            output.register_hook(lambda gradient: gradients.__setitem__("value", gradient))

        handle = model.layer4.register_forward_hook(capture)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(tensor).reshape(-1)
            logits[0].backward()
        handle.remove()
        activation = activations["value"].detach()
        gradient = gradients["value"].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        overlay = _overlay_png(image, cam[0, 0])
        score = float(torch.sigmoid(logits.detach())[0].cpu())
    else:
        with torch.inference_mode():
            logits = model(tensor).reshape(-1)
            score = float(torch.sigmoid(logits)[0].cpu())

    positive = score >= float(info["threshold"])
    return {
        "status": "scored",
        "score": score,
        "threshold": float(info["threshold"]),
        "predicted_label": "grade_2_to_4" if positive else "grade_0_to_1",
        "model_version": info["model_version"],
        "overlay_data_url": overlay,
        "overlay_label": "Regions influencing the model score" if overlay else None,
        "research_only": True,
    }
