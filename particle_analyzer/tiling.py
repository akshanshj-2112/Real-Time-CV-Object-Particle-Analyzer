"""SAHI-style tile planning for high-resolution images."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    index: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1


def auto_grid(width: int, height: int, model_imgsz: int) -> int:
    """Pick a grid so each tile is downscaled by at most ~1.6× when fed to the model."""
    long_side = max(width, height)
    for grid in (1, 2, 3, 4):
        if long_side / grid <= 1.6 * model_imgsz:
            return grid
    return 4


def generate_tiles(width: int, height: int, grid: int, overlap: float = 0.2) -> list[Tile]:
    """`grid × grid` tiles, each padded by `overlap` × tile step on every inner side."""
    if grid <= 1:
        return [Tile(0, 0, 0, width, height)]
    if not 0 <= overlap < 0.5:
        raise ValueError("overlap must be in [0, 0.5)")
    step_x, step_y = width / grid, height / grid
    pad_x, pad_y = int(step_x * overlap), int(step_y * overlap)
    tiles = []
    for r in range(grid):
        for c in range(grid):
            tiles.append(
                Tile(
                    index=len(tiles),
                    x1=max(0, int(c * step_x) - pad_x),
                    y1=max(0, int(r * step_y) - pad_y),
                    x2=min(width, int((c + 1) * step_x) + pad_x),
                    y2=min(height, int((r + 1) * step_y) + pad_y),
                )
            )
    return tiles


def touches_inner_seam(bbox: tuple[int, int, int, int], tile: Tile, img_w: int, img_h: int, tol: int = 2) -> bool:
    """True if a (full-image) bbox touches a tile edge that is *inside* the image."""
    x, y, w, h = bbox
    return (
        (tile.x1 > 0 and x <= tile.x1 + tol)
        or (tile.y1 > 0 and y <= tile.y1 + tol)
        or (tile.x2 < img_w and x + w >= tile.x2 - tol)
        or (tile.y2 < img_h and y + h >= tile.y2 - tol)
    )
