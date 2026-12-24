"""Filters applied after segmentation: artifacts, cross-tile duplicates, border truncation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Instance


# --------------------------------------------------------------------------- overlap helpers
def _bbox_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def mask_overlap(a: Instance, b: Instance) -> int:
    """Number of pixels shared by two instances (exact, mask-level)."""
    inter = _bbox_intersection(a.bbox, b.bbox)
    if inter is None:
        return 0
    x1, y1, x2, y2 = inter
    ax, ay = a.bbox[:2]
    bx, by = b.bbox[:2]
    ma = a.mask[y1 - ay : y2 - ay, x1 - ax : x2 - ax]
    mb = b.mask[y1 - by : y2 - by, x1 - bx : x2 - bx]
    return int(np.logical_and(ma, mb).sum())


# --------------------------------------------------------------------------- artifact filter
@dataclass(frozen=True)
class ArtifactFilter:
    min_area_px: int = 12
    max_area_frac: float = 0.35  # of the tile: "the whole background" masks
    max_elongation: float = 10.0  # rotated-rect long/short side
    min_solidity: float = 0.0  # area / convex-hull area; 0 disables
    # "Looks like background" test for segment-everything models: a mask covering at least
    # `background_min_area_frac` of the tile with fewer than `background_max_fg_frac` of its
    # pixels classed as foreground is empty background, not a particle. 0 disables.
    background_max_fg_frac: float = 0.0
    background_min_area_frac: float = 0.02


def foreground_map(gray: np.ndarray, invert: bool | None = None) -> np.ndarray:
    """Binary map of 'particle-like' pixels: flattened background + Otsu.

    Used to reject masks that FastSAM draws around empty background.
    """
    if invert is None:
        invert = detect_dark_background(gray)
    work = cv2.bitwise_not(gray) if invert else gray
    bg = estimate_background(work)
    fg_signal = cv2.subtract(bg, work)
    _, fg = cv2.threshold(cv2.GaussianBlur(fg_signal, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return fg > 0


def detect_dark_background(gray: np.ndarray, band: int = 4) -> bool:
    """True if particles are bright on a dark background (SEM / fluorescence).

    The border is mostly background, so we check which side of the image's own
    Otsu threshold the border falls on. That works for mid-grey backgrounds too,
    unlike a fixed `< 127` test.
    """
    border = np.concatenate(
        [gray[:band].ravel(), gray[-band:].ravel(), gray[:, :band].ravel(), gray[:, -band:].ravel()]
    )
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.median(border)) < otsu


def estimate_background(gray: np.ndarray) -> np.ndarray:
    """Smooth illumination field; the large blur is done at 1/4 scale (~18× faster, same result)."""
    h, w = gray.shape[:2]
    sigma = max(21.0, min(h, w) / 12.0)
    if max(h, w) <= 512:
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    return cv2.resize(
        cv2.GaussianBlur(small, (0, 0), sigmaX=max(5.0, sigma / 4)), (w, h), interpolation=cv2.INTER_LINEAR
    )


def is_artifact(inst: Instance, tile_w: int, tile_h: int, f: ArtifactFilter, fg: np.ndarray | None = None) -> bool:
    area = inst.area_px
    if area < f.min_area_px or area >= f.max_area_frac * tile_w * tile_h:
        return True
    cnt = inst.contour
    if len(cnt) < 3:
        return True
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    if max(rw, rh) / max(1.0, min(rw, rh)) > f.max_elongation:
        return True
    if f.min_solidity > 0:
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if hull > 0 and area / hull < f.min_solidity:
            return True
    if f.background_max_fg_frac > 0 and fg is not None and area >= f.background_min_area_frac * tile_w * tile_h:
        x, y, w, h = inst.bbox
        if fg[y : y + h, x : x + w][inst.mask].mean() < f.background_max_fg_frac:
            return True
    return False


# --------------------------------------------------------------------------- cross-tile dedup
def merge_tiles(
    instances: list[Instance],
    iou_thresh: float = 0.5,
    fragment_containment: float = 0.7,
) -> list[Instance]:
    """Remove duplicates created by overlapping tiles.

    * Only instances from **different** tiles are compared. Within one tile the
      model's own NMS already ran, so a small satellite sitting on a large sphere
      survives (the old bbox-containment rule deleted it).
    * Whole particles are kept before seam-cut fragments, then by confidence.
    * A pair is a duplicate if mask IoU ≥ `iou_thresh`, or if a seam-cut fragment
      lies mostly (≥ `fragment_containment`) inside an already-kept particle.
    """
    order = sorted(instances, key=lambda i: (not i.touches_seam, i.score or 0.0), reverse=True)
    kept: list[Instance] = []
    for cand in order:
        dup = False
        for k in kept:
            if k.tile == cand.tile:
                continue
            inter = mask_overlap(cand, k)
            if inter == 0:
                continue
            union = cand.area_px + k.area_px - inter
            if inter / union >= iou_thresh or (cand.touches_seam and inter / cand.area_px >= fragment_containment):
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


# --------------------------------------------------------------------------- border handling
def split_border(
    instances: list[Instance], img_w: int, img_h: int, margin: int = 1
) -> tuple[list[Instance], list[Instance]]:
    """(kept, excluded): particles whose bbox reaches the outer `margin` px are truncated."""
    kept, excluded = [], []
    for inst in instances:
        x, y, w, h = inst.bbox
        if x < margin or y < margin or x + w > img_w - margin or y + h > img_h - margin:
            excluded.append(inst)
        else:
            kept.append(inst)
    return kept, excluded


def miles_lantuejoul_weight(bbox: tuple[int, int, int, int], img_w: int, img_h: int) -> float:
    """Correction for border exclusion (Miles 1974, Lantuéjoul 1980).

    A particle of size w×h can only lie fully inside the frame in (W−w)(H−h) of the
    W·H possible positions, so large particles are under-sampled. Weighting each
    kept particle by W·H / ((W−w)(H−h)) removes that bias.
    """
    _, _, w, h = bbox
    free = (img_w - w) * (img_h - h)
    return float(img_w * img_h / free) if free > 0 else float("nan")
