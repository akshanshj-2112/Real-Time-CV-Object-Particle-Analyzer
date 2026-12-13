import cv2
import numpy as np


def compute_particle_metrics(
    contour: np.ndarray,
    pixel_to_micron: float = 1.0,
) -> dict:
    """
    Compute geometric metrics for a single particle contour.
    pixel_to_micron: physical micrometers per 1 pixel (default 1.0 = pixel units).
    """
    area_px = float(cv2.contourArea(contour))
    eq_diameter_px = float(np.sqrt((4.0 * area_px) / np.pi))

    # Rotated bounding box gives true major/minor axes regardless of particle tilt
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    major_px = float(max(w, h))
    minor_px = float(min(w, h))
    aspect_ratio = (major_px / minor_px) if minor_px > 0 else 1.0

    # Centroid (center point) for labeling
    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
    else:
        x, y, bw, bh = cv2.boundingRect(contour)
        cx, cy = x + bw // 2, y + bh // 2

    return {
        "area_px": round(area_px, 2),
        "area_um2": round(area_px * (pixel_to_micron ** 2), 4),
        "eq_diameter_px": round(eq_diameter_px, 2),
        "eq_diameter_um": round(eq_diameter_px * pixel_to_micron, 4),
        "aspect_ratio": round(aspect_ratio, 2),
        "centroid": (cx, cy),
    }