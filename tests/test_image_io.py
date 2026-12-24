import io

import numpy as np
import pytest
from PIL import Image

from particle_analyzer.image_io import crop_info_bar, load_image


def encode(arr, fmt="PNG", mode=None):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


def test_16bit_tiff_is_stretched_not_blackened():
    arr = np.linspace(1000, 4000, 64 * 64).reshape(64, 64).astype(np.uint16)
    out = load_image(encode(arr, "TIFF"))
    assert out.bgr.dtype == np.uint8 and out.bgr.shape == (64, 64, 3)
    assert out.bgr.max() > 200  # a naive >> 8 would leave the max at 15
    assert out.notes


def test_grayscale_and_rgba():
    assert load_image(encode(np.zeros((10, 12), np.uint8))).bgr.shape == (10, 12, 3)
    rgba = np.zeros((10, 12, 4), np.uint8)
    assert load_image(encode(rgba)).bgr[0, 0].tolist() == [255, 255, 255]  # transparent → white


def test_crop_info_bar():
    img = np.zeros((100, 50, 3), np.uint8)
    assert crop_info_bar(img, 20).shape == (80, 50, 3)
    with pytest.raises(ValueError):
        crop_info_bar(img, 95)
