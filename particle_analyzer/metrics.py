"""Per-particle shape descriptors and particle-size-distribution statistics.

Definitions follow ISO 9276-6 (descriptors) and ISO 9276-1/-2 (distributions).
All lengths are computed in pixels first, then converted once with the calibration,
so a unit change can never mix pixel and physical values.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .calibration import Calibration
from .postprocess import miles_lantuejoul_weight
from .types import Instance

WEIGHTINGS = ("number", "area", "volume")  # Q0, Q2, Q3 in ISO 9276-1

COLUMNS = [
    "id",
    "x",
    "y",
    "area_px",
    "d_eq_px",
    "area",
    "d_eq",
    "perimeter",
    "feret_max",
    "feret_min",
    "aspect_ratio",
    "circularity",
    "solidity",
    "confidence",
    "ml_weight",
]


def feret_diameters(contour: np.ndarray) -> tuple[float, float]:
    """(max Feret, min Feret) in px via the convex hull.

    Max Feret = longest distance between two hull points.
    Min Feret = smallest caliper width = min over hull edges of the farthest
    hull point from that edge's line (exact for convex polygons).
    """
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        span = float(np.ptp(hull, axis=0).max()) + 1.0 if len(hull) else 0.0
        return span, 1.0
    diff = hull[:, None, :] - hull[None, :, :]
    fmax = float(np.sqrt((diff**2).sum(-1)).max())
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > 0
    normals = np.stack([-edges[valid, 1], edges[valid, 0]], axis=1) / lengths[valid, None]
    # dists[e, p] = distance of hull point p from the line through edge e
    dists = np.abs(((hull[None, :, :] - hull[valid][:, None, :]) * normals[:, None, :]).sum(-1))
    fmin = float(dists.max(axis=1).min())
    # Contours run through pixel centres; add one pixel so a 1-px line has width 1, not 0.
    return fmax + 1.0, fmin + 1.0


def measure(inst: Instance, idx: int, calib: Calibration, img_w: int, img_h: int) -> dict:
    cnt = inst.contour
    area_px = inst.area_px  # pixel count, not polygon area: polygon area under-reads small particles
    d_eq_px = float(np.sqrt(4.0 * area_px / np.pi))
    perim_px = float(cv2.arcLength(cnt, closed=True)) if len(cnt) >= 3 else 0.0
    fmax, fmin = feret_diameters(cnt) if len(cnt) >= 1 else (0.0, 0.0)
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) if len(cnt) >= 3 else 0.0
    m = cv2.moments(inst.mask.astype(np.uint8), binaryImage=True)
    x0, y0 = inst.bbox[:2]
    cx = x0 + m["m10"] / m["m00"] if m["m00"] else x0
    cy = y0 + m["m01"] / m["m00"] if m["m00"] else y0
    return {
        "id": idx,
        "x": round(cx, 1),
        "y": round(cy, 1),
        "area_px": area_px,
        "d_eq_px": round(d_eq_px, 3),
        "area": calib.area(area_px),
        "d_eq": calib.length(d_eq_px),
        "perimeter": calib.length(perim_px),
        "feret_max": calib.length(fmax),
        "feret_min": calib.length(fmin),
        "aspect_ratio": round(fmax / fmin, 3) if fmin > 0 else np.nan,
        # 4πA/P² is 1 for a perfect circle; clip because digitised perimeters are slightly short on tiny blobs
        "circularity": round(min(1.0, 4 * np.pi * area_px / perim_px**2), 3) if perim_px > 0 else np.nan,
        "solidity": round(min(1.0, area_px / hull_area), 3) if hull_area > 0 else np.nan,
        "confidence": round(inst.score, 3) if inst.score is not None else np.nan,
        "ml_weight": miles_lantuejoul_weight(inst.bbox, img_w, img_h),
    }


def measure_all(instances: list[Instance], calib: Calibration, img_w: int, img_h: int) -> pd.DataFrame:
    rows = [measure(inst, i, calib, img_w, img_h) for i, inst in enumerate(instances, start=1)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs["unit"] = calib.unit
    return df


# --------------------------------------------------------------------------- distributions
def _basis_weights(d: np.ndarray, weighting: str) -> np.ndarray:
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    power = {"number": 0, "area": 2, "volume": 3}[weighting]
    return d.astype(np.float64) ** power


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float | np.ndarray) -> np.ndarray:
    """Quantile of a weighted sample (midpoint rule; equals np.percentile 'hazen' for equal weights)."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w) - 0.5 * w
    cum /= w.sum()
    return np.interp(q, cum, v)


def cumulative_curve(df: pd.DataFrame, weighting: str = "number", ml_correction: bool = False) -> pd.DataFrame:
    """Undersize curve Q(x): % of particles (by the chosen weighting) smaller than x."""
    if df.empty:
        return pd.DataFrame({"d": [], "cum_pct": []})
    d = df["d_eq"].to_numpy(float)
    w = _basis_weights(d, weighting) * (df["ml_weight"].to_numpy(float) if ml_correction else 1.0)
    order = np.argsort(d)
    return pd.DataFrame({"d": d[order], "cum_pct": 100.0 * np.cumsum(w[order]) / w.sum()})


def distribution_stats(df: pd.DataFrame, weighting: str = "number", ml_correction: bool = False) -> dict:
    unit = df.attrs.get("unit", "px")
    if df.empty:
        return {"count": 0, "unit": unit, "weighting": weighting}
    d = df["d_eq"].to_numpy(float)
    w = _basis_weights(d, weighting)
    if ml_correction:
        w = w * df["ml_weight"].to_numpy(float)
    d10, d50, d90 = weighted_quantile(d, w, [0.10, 0.50, 0.90])
    mean = float(np.average(d, weights=w))
    return {
        "count": len(d),
        "unit": unit,
        "weighting": weighting,
        "ml_corrected": ml_correction,
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
        "span": float((d90 - d10) / d50) if d50 > 0 else float("nan"),
        "mean": mean,
        "std": float(np.sqrt(np.average((d - mean) ** 2, weights=w))),
        "mean_aspect_ratio": float(df["aspect_ratio"].mean()),
        "mean_circularity": float(df["circularity"].mean()),
        # Sauter mean diameter D[3,2]: standard in powder and spray characterisation
        "d32": float((d**3).sum() / (d**2).sum()),
        "d43": float((d**4).sum() / (d**3).sum()),
    }
