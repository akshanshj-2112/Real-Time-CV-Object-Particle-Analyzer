"""Week 1 learning script: Otsu threshold + findContours on well-separated objects.

Kept as a teaching example; the app uses particle_analyzer.engines.watershed instead.

    python examples/week1_contours.py sample_images/synthetic_particles.png [--show]
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np


def preprocess_image(image: np.ndarray, invert: bool = True, blur: int = 5, morph: int = 3) -> np.ndarray:
    """Grayscale → Gaussian blur → Otsu → opening (noise) → closing (holes)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur | 1, blur | 1), 0)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, mode + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def detect_objects(image: np.ndarray, min_area: int = 100, invert: bool = True):
    mask = preprocess_image(image, invert)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated, results = image.copy(), []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        results.append({"id": len(results) + 1, "area_px": round(float(area), 1), "bbox": (x, y, w, h)})
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 2)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 1)
        cv2.putText(annotated, f"#{len(results)}", (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return annotated, mask, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--light-objects", action="store_true", help="objects brighter than the background")
    ap.add_argument("--show", action="store_true", help="open OpenCV windows (needs a desktop)")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    annotated, mask, results = detect_objects(img, invert=not a.light_objects)
    print(f"{len(results)} objects")
    for r in results:
        print(f"  #{r['id']}: area={r['area_px']} px, bbox={r['bbox']}")
    cv2.imwrite("week1_output.png", annotated)
    if a.show:
        cv2.imshow("mask", mask)
        cv2.imshow("objects", annotated)
        cv2.waitKey(0)
