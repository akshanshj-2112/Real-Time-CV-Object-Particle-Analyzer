"""Pixel-to-physical scale calibration."""

from __future__ import annotations

from dataclasses import dataclass

UNITS = ("px", "nm", "µm")


@dataclass(frozen=True)
class Calibration:
    """`units_per_px` physical units correspond to one pixel edge."""

    unit: str = "px"
    units_per_px: float = 1.0

    def __post_init__(self) -> None:
        if self.unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {self.unit!r}")
        if self.units_per_px <= 0:
            raise ValueError("units_per_px must be positive")
        if self.unit == "px" and self.units_per_px != 1.0:
            raise ValueError("a 'px' calibration must have units_per_px == 1")

    @classmethod
    def from_scale_bar(cls, bar_px: float, bar_value: float, unit: str) -> Calibration:
        if bar_px <= 0 or bar_value <= 0:
            raise ValueError("scale bar length and value must be positive")
        return cls(unit=unit, units_per_px=bar_value / bar_px)

    @property
    def is_calibrated(self) -> bool:
        return self.unit != "px"

    def length(self, px: float) -> float:
        return px * self.units_per_px

    def area(self, px2: float) -> float:
        return px2 * self.units_per_px**2
