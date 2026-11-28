import io

import numpy as np
import pytest
from PIL import Image

from app.preprocess import InvalidImageError, preprocess
from tests.helpers import make_image_bytes

IDENTITY = {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_output_shape_and_dtype(fmt):
    out = preprocess(make_image_bytes(fmt=fmt), size=224, **IDENTITY)
    assert out.shape == (3, 224, 224)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_rgb_channel_order():
    out = preprocess(make_image_bytes(color=(255, 0, 0), fmt="PNG"), size=8, **IDENTITY)
    np.testing.assert_allclose(out[:, 0, 0], [1.0, 0.0, 0.0])


def test_bgr_channel_order():
    out = preprocess(
        make_image_bytes(color=(255, 0, 0), fmt="PNG"), size=8, color_order="BGR", **IDENTITY
    )
    np.testing.assert_allclose(out[:, 0, 0], [0.0, 0.0, 1.0])


def test_normalization():
    out = preprocess(
        make_image_bytes(color=(255, 255, 255), fmt="PNG"),
        size=8,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    np.testing.assert_allclose(out, 1.0)


def test_grayscale_converted_to_three_channels():
    buf = io.BytesIO()
    Image.new("L", (10, 10), 128).save(buf, format="PNG")
    assert preprocess(buf.getvalue(), size=16, **IDENTITY).shape == (3, 16, 16)


@pytest.mark.parametrize("data", [b"", b"not an image", make_image_bytes()[:50]])
def test_invalid_bytes_raise(data):
    with pytest.raises(InvalidImageError):
        preprocess(data, size=224, **IDENTITY)
