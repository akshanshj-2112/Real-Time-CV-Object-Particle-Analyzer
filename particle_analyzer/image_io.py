"""Robust image loading: 8/16/32-bit, grayscale, RGBA, EXIF rotation, multi-page TIFF."""

from __future__ import annotations

import io as _io  # stdlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 10_000  # refuse anything larger: a 10k×10k RGB image is already 300 MB in memory


@dataclass
class LoadedImage:
    bgr: np.ndarray  # uint8, (H, W, 3)
    source_dtype: str  # original bit depth, e.g. "uint16"
    notes: list[str]


def _to_uint8(arr: np.ndarray, notes: list[str]) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    # Microscope TIFFs are often 12/16-bit with the signal in a narrow band.
    # A percentile stretch keeps contrast; a plain `>> 8` would make them nearly black.
    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1
    notes.append(f"{arr.dtype} image stretched to 8-bit (0.5–99.5 percentile)")
    return np.clip((arr.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def load_image(data: bytes | str | Path) -> LoadedImage:
    raw = Path(data).read_bytes() if isinstance(data, (str, Path)) else data
    notes: list[str] = []
    with Image.open(_io.BytesIO(raw)) as im:
        if getattr(im, "n_frames", 1) > 1:
            notes.append(f"multi-page file: using page 1 of {im.n_frames}")
            im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB")
            notes.append("transparency flattened onto white")
        arr = np.asarray(im)
    src_dtype = str(arr.dtype)
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    arr = _to_uint8(arr, notes)
    if max(arr.shape[:2]) > MAX_SIDE:
        raise ValueError(f"image is {arr.shape[1]}×{arr.shape[0]} px; the limit is {MAX_SIDE} px per side")
    bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return LoadedImage(bgr=np.ascontiguousarray(bgr), source_dtype=src_dtype, notes=notes)


def crop_info_bar(bgr: np.ndarray, bottom_px: int) -> np.ndarray:
    """Remove the microscope's data bar (text + scale bar) from the bottom of the image."""
    if bottom_px <= 0:
        return bgr
    if bottom_px >= bgr.shape[0] - 16:
        raise ValueError("crop would remove the whole image")
    return bgr[: bgr.shape[0] - bottom_px]
