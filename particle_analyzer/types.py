"""Core data types shared by every engine and post-processing step."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Instance:
    """One segmented particle.

    The mask is stored as a boolean crop of the bounding box, not a full-image
    array, so 1,000 particles on a 6 MP image stay cheap in memory.
    """

    mask: np.ndarray  # bool, shape (h, w): crop of the bbox
    bbox: tuple[int, int, int, int]  # x, y, w, h in full-image pixels
    score: float | None = None  # model confidence (None for classical engines)
    tile: int = 0  # index of the tile that produced it
    touches_seam: bool = False  # cut by an internal tile edge (likely a fragment)

    @property
    def area_px(self) -> int:
        return int(self.mask.sum())

    @property
    def contour(self) -> np.ndarray:
        """Largest external contour in full-image coordinates, shape (N, 1, 2)."""
        cnts, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return np.empty((0, 1, 2), dtype=np.int32)
        cnt = max(cnts, key=cv2.contourArea)
        x, y, _, _ = self.bbox
        return cnt + np.array([[[x, y]]], dtype=cnt.dtype)

    @classmethod
    def from_mask(
        cls,
        mask: np.ndarray,
        offset: tuple[int, int] = (0, 0),
        score: float | None = None,
        tile: int = 0,
        keep_largest: bool = True,
    ) -> Instance | None:
        """Build an instance from a (tile- or image-sized) binary mask.

        Only the largest connected component is kept: model masks sometimes carry
        a few stray pixels elsewhere, which would otherwise inflate the area.
        """
        m = (mask > 0).astype(np.uint8)
        if keep_largest:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1:
                return None
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h = (int(v) for v in stats[best, :4])
            crop = labels[y : y + h, x : x + w] == best
        else:
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                return None
            x, y = int(xs.min()), int(ys.min())
            w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
            crop = m[y : y + h, x : x + w].astype(bool)
        ox, oy = offset
        return cls(mask=crop, bbox=(x + ox, y + oy, w, h), score=score, tile=tile)


@dataclass
class AnalysisResult:
    """Everything the UI, CLI and reports need from one run."""

    engine: str
    instances: list[Instance]
    excluded: list[Instance]  # dropped by border exclusion (drawn grey in the overlay)
    table: object  # pandas.DataFrame, one row per kept particle
    stats: dict
    elapsed_ms: float
    image_shape: tuple[int, int]
    meta: dict = field(default_factory=dict)
