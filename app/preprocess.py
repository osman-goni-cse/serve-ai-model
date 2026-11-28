import io
from collections.abc import Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as an image."""


def preprocess(
    data: bytes,
    size: int,
    mean: Sequence[float],
    std: Sequence[float],
    color_order: str = "RGB",
) -> np.ndarray:
    """Decode image bytes into a normalized float32 CHW array of shape (3, size, size)."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            array = np.asarray(img, dtype=np.float32) / 255.0  # HWC, RGB, [0, 1]
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError("could not decode image") from exc

    if color_order == "BGR":
        array = array[..., ::-1]
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))  # HWC -> CHW
