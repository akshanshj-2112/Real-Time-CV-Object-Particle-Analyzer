"""YOLOv8-seg and FastSAM through one code path (they share the Ultralytics predict API)."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..postprocess import ArtifactFilter, foreground_map, is_artifact, merge_tiles
from ..tiling import auto_grid, generate_tiles, touches_inner_seam
from ..types import Instance


@lru_cache(maxsize=1)
def load_model(weights: str, kind: str):
    """Load once per process. (The Streamlit app wraps this in st.cache_resource as well.)"""
    gc.collect()
    if kind == "fastsam":
        from ultralytics import FastSAM

        return FastSAM(weights)
    from ultralytics import YOLO

    return YOLO(weights)


def trained_imgsz(model, default: int = 640) -> int:
    """Read the training resolution from the checkpoint instead of guessing from the file name."""
    args = (getattr(model, "ckpt", None) or {}).get("train_args", {}) or {}
    size = args.get("imgsz", default)
    return int(size if isinstance(size, (int, float)) else max(size))


@dataclass
class UltralyticsEngine:
    weights: str
    kind: str = "yolo"  # "yolo" | "fastsam"
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int | None = None  # None = from checkpoint (YOLO) or 1024 (FastSAM)
    grid: int | None = None  # None = auto from image size
    overlap: float = 0.2
    device: str | None = None  # None = Ultralytics picks cuda / mps / cpu
    artifact: ArtifactFilter = field(default_factory=ArtifactFilter)
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("yolo", "fastsam"):
            raise ValueError("kind must be 'yolo' or 'fastsam'")
        if self.kind == "yolo" and not Path(self.weights).exists():
            raise FileNotFoundError(f"weights not found: {self.weights}")
        if not self.name:
            self.name = "FastSAM-s" if self.kind == "fastsam" else Path(self.weights).stem
        self.model = load_model(self.weights, self.kind)
        if self.imgsz is None:
            self.imgsz = 1024 if self.kind == "fastsam" else trained_imgsz(self.model)
        self.last_grid = 1

    def describe(self) -> dict:
        return {
            "engine": self.name,
            "kind": self.kind,
            "weights": Path(self.weights).name,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "grid": self.last_grid,
            "overlap": self.overlap,
            "artifact_filter": self.artifact.__dict__,
        }

    def segment(self, bgr: np.ndarray) -> list[Instance]:
        h, w = bgr.shape[:2]
        grid = self.grid or auto_grid(w, h, self.imgsz)
        self.last_grid = grid
        tiles = generate_tiles(w, h, grid, self.overlap)
        tiled = grid > 1
        art = self.artifact
        if tiled:  # a single particle should never fill a quarter of a tile
            art = ArtifactFilter(**{**art.__dict__, "max_area_frac": min(art.max_area_frac, 0.25)})
        fg = None
        if art.background_max_fg_frac > 0:
            fg = foreground_map(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

        found: list[Instance] = []
        for tile in tiles:
            crop = bgr[tile.y1 : tile.y2, tile.x1 : tile.x2]
            res = self.model.predict(
                crop,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                retina_masks=(self.kind == "yolo"),
                max_det=250,
                verbose=False,
                device=self.device,
            )[0]
            if res.masks is None:
                continue
            masks = res.masks.data.cpu().numpy() > 0.5
            scores = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.ones(len(masks))
            for mask, score in zip(masks, scores, strict=False):
                if mask.shape != crop.shape[:2]:
                    mask = cv2.resize(mask.astype(np.uint8), (tile.w, tile.h), interpolation=cv2.INTER_NEAREST)
                inst = Instance.from_mask(mask, offset=(tile.x1, tile.y1), score=float(score), tile=tile.index)
                if inst is None or is_artifact(inst, tile.w, tile.h, art, fg):
                    continue
                inst.touches_seam = tiled and touches_inner_seam(inst.bbox, tile, w, h)
                found.append(inst)
        gc.collect()
        return merge_tiles(found) if tiled else found
