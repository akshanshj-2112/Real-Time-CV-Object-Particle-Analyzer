"""Synthetic micrographs with exact ground truth, for tests and sanity checks.

Real ground truth is expensive; a synthetic image with known diameters tells you
immediately whether a change broke counting, splitting or size measurement.
"""

from __future__ import annotations

import cv2
import numpy as np


def discs(
    width: int = 800,
    height: int = 600,
    n: int = 25,
    radius_range: tuple[int, int] = (8, 40),
    touching: bool = False,
    noise: float = 4.0,
    dark_on_light: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """Return (bgr image, list of full-image bool masks, list of true diameters in px).

    With `touching=False`, discs never overlap and stay off the border.
    With `touching=True`, discs are placed in touching pairs (the watershed case).
    """
    rng = np.random.default_rng(seed)
    bg, fg = (215, 70) if dark_on_light else (35, 190)
    img = np.full((height, width), bg, np.float32)
    occupied = np.zeros((height, width), np.uint8)
    masks, diams = [], []
    tries = 0
    while len(masks) < n and tries < 20_000:
        tries += 1
        r = int(rng.integers(*radius_range))
        cx, cy = int(rng.integers(r + 3, width - r - 3)), int(rng.integers(r + 3, height - r - 3))
        centres = [(cx, cy, r)]
        if touching:
            ang = rng.uniform(0, 2 * np.pi)
            r2 = int(rng.integers(*radius_range))
            d = r + r2 - 2  # slight overlap, like real touching particles
            c2 = (int(cx + d * np.cos(ang)), int(cy + d * np.sin(ang)), r2)
            if not (r2 + 3 <= c2[0] < width - r2 - 3 and r2 + 3 <= c2[1] < height - r2 - 3):
                continue
            centres.append(c2)
        group = np.zeros_like(occupied)
        for x, y, rr in centres:
            cv2.circle(group, (x, y), rr + 4, 1, -1)
        if (group & occupied).any():
            continue
        occupied |= group
        for x, y, rr in centres:
            m = np.zeros((height, width), np.uint8)
            cv2.circle(m, (x, y), rr, 1, -1)
            img[m > 0] = fg + rng.normal(0, 6)
            masks.append(m.astype(bool))
            diams.append(float(np.sqrt(4 * m.sum() / np.pi)))
    img = cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, noise, img.shape)
    gray = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), masks, diams


def to_yolo_labels(masks: list[np.ndarray]) -> str:
    """Ground-truth masks → YOLO-seg polygon label text (class 0, normalised coords)."""
    lines = []
    for m in masks:
        h, w = m.shape
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        lines.append("0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly))
    return "\n".join(lines) + "\n"
