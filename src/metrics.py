import cv2
import numpy as np
import pandas as pd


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


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """
    Convert a list of per-particle metric dicts into a clean Pandas DataFrame.
    """
    if not results:
        return pd.DataFrame(
            columns=[
                "id",
                "area_px",
                "area_um2",
                "eq_diameter_px",
                "eq_diameter_um",
                "aspect_ratio",
            ]
        )

    df = pd.DataFrame(results)
    # Drop raw centroid tuples from the tabular export if present
    cols = [c for c in df.columns if c != "centroid"]
    return df[cols]


def compute_distribution_stats(df: pd.DataFrame, unit: str = "px") -> dict:
    """
    Compute standard Particle Size Distribution (PSD) summary statistics.
    unit: 'px' for pixels or 'um' for micrometers.
    """
    col = "eq_diameter_um" if unit == "um" else "eq_diameter_px"
    if df.empty or col not in df.columns:
        return {"count": 0}

    diameters = df[col]
    d10 = float(np.percentile(diameters, 10))
    d50 = float(np.percentile(diameters, 50))
    d90 = float(np.percentile(diameters, 90))
    span = (d90 - d10) / d50 if d50 > 0 else 0.0

    return {
        "count": int(len(df)),
        "mean_diameter": round(float(diameters.mean()), 2),
        "std_diameter": round(float(diameters.std(ddof=0)), 2),
        "d10": round(d10, 2),
        "d50": round(d50, 2),
        "d90": round(d90, 2),
        "span": round(span, 3),
        "mean_aspect_ratio": round(float(df["aspect_ratio"].mean()), 2),
        "unit": unit,
    }