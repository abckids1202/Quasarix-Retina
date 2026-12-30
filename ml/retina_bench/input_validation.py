from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False


def _quality_reason(image: Image.Image, max_dimension: int = 8000, min_dimension: int = 32) -> str | None:
    width, height = image.size
    if width > max_dimension or height > max_dimension:
        return "Image dimensions exceed the supported limit."
    if width < min_dimension or height < min_dimension:
        return "Image dimensions are too small to process."
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if float(pixels.std()) < 1.0:
        return "Image is blank or nearly uniform."
    return None


def decode_image_bytes(payload: bytes, max_dimension: int = 8000) -> tuple[Image.Image | None, str | None]:
    try:
        with Image.open(BytesIO(payload)) as source:
            source.load()
            reason = _quality_reason(source, max_dimension=max_dimension)
            if reason:
                return None, reason
            return source.convert("RGB"), None
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return None, "File is not a readable image."


def read_validated_image(path: str | Path, max_dimension: int = 8000) -> tuple[Image.Image | None, str | None]:
    try:
        with Image.open(Path(path)) as source:
            source.load()
            reason = _quality_reason(source, max_dimension=max_dimension)
            if reason:
                return None, reason
            return source.convert("RGB"), None
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return None, "File is not a readable image."
