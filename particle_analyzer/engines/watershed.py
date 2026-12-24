"""Classical marker-controlled watershed (OpenCV). No model, fully deterministic."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed as sk_watershed

from ..postprocess import detect_dark_background, estimate_background
from ..types import Instance


@dataclass
class WatershedEngine:
    min_area_px: int = 50
    split_sensitivity: float = 0.5  # seed threshold, fraction of each blob's max distance; higher = more splitting
    flatten_background: bool = True
    fill_holes: bool = True
    dark_background: bool | None = None  # None = auto-detect
    name: str = "Watershed"

    def describe(self) -> dict:
        return {"engine": self.name, **asdict(self)}

    def segment(self, bgr: np.ndarray) -> list[Instance]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dark_bg = detect_dark_background(gray) if self.dark_background is None else self.dark_background
        self.last_dark_background = dark_bg
        # Make particles dark on a light background, whatever the modality
        work = cv2.bitwise_not(gray) if dark_bg else gray

        if self.flatten_background:
            signal = cv2.subtract(estimate_background(work), work)
            _, binary = cv2.threshold(cv2.GaussianBlur(signal, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(
                cv2.GaussianBlur(work, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        if self.fill_holes:  # hollow / ring-shaped particles (vesicles, shells) become solid discs
            opened = ndimage.binary_fill_holes(opened > 0).astype(np.uint8) * 255

        dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
        if dist.max() <= 0:
            return []
        # Seeds = pixels far from any edge, thresholded against the maximum of *their own* blob.
        # v1 used the global maximum, which silently dropped every particle smaller than
        # split_sensitivity × the largest one (a size-biased PSD).
        blob_n, blob_lbl = cv2.connectedComponents(opened)
        blob_max = ndimage.maximum(dist, blob_lbl, index=np.arange(blob_n))
        seeds = ((dist > self.split_sensitivity * blob_max[blob_lbl]) & (opened > 0)).astype(np.uint8)
        _, seed_lbl = cv2.connectedComponents(seeds)

        # Flood the inverted distance map inside the foreground mask (scikit-image).
        # v1 flooded the raw image with cv2.watershed, whose boundaries snap to the strongest
        # intensity edge: for rimmed/hollow particles that is the inner edge of the rim, which
        # under-sized them. On the distance map, boundaries fall on the neck between touching
        # particles, and `mask=` stops regions at the particle outline.
        labels = sk_watershed(-dist, markers=seed_lbl, mask=opened > 0)

        # One pass over the label image (the old code built a full-image mask per label: O(labels × pixels))
        instances: list[Instance] = []
        for label, sl in enumerate(ndimage.find_objects(labels), start=1):
            if sl is None:
                continue
            crop = labels[sl] == label
            if crop.sum() < self.min_area_px:
                continue
            inst = Instance.from_mask(crop.astype(np.uint8), offset=(sl[1].start, sl[0].start))
            if inst is not None:
                instances.append(inst)
        return instances
