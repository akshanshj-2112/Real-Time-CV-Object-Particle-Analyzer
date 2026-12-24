"""The interface every segmentation engine implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..types import Instance


@runtime_checkable
class Engine(Protocol):
    name: str

    def segment(self, bgr: np.ndarray) -> list[Instance]:
        """Return one Instance per particle, in full-image coordinates.

        Engines do NOT apply border exclusion or measurement. Those happen once,
        in `pipeline.analyze`, so every engine is measured identically.
        """
        ...

    def describe(self) -> dict:
        """Parameters that produced the result (written into every report)."""
        ...
