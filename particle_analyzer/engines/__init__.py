"""Engine registry: build any engine from a name + parameters."""

from __future__ import annotations

from pathlib import Path

from ..postprocess import ArtifactFilter
from .base import Engine
from .ultralytics_engine import UltralyticsEngine
from .watershed import WatershedEngine

ROOT = Path(__file__).resolve().parents[2]

# One place that knows about model files. Add a new fine-tuned model here, not in the UI.
MODELS = {
    "Multi-Domain v2 (YOLOv8s-seg)": {
        "kind": "yolo",
        "weights": str(ROOT / "models" / "multidomain_v2_yolov8s_seg.pt"),
        "sha256": "a6f4966c7a5e0978d47fb22e0ba4e5e6d0a60ea47373062f0be75c34a2fe2f0b",
    },
    "Zero-shot FastSAM-s": {"kind": "fastsam", "weights": "FastSAM-s.pt", "sha256": None},
}

# FastSAM segments "everything", background included, so it gets stricter filters.
FASTSAM_FILTER = ArtifactFilter(min_area_px=20, min_solidity=0.6, background_max_fg_frac=0.15)


def build_engine(name: str, **params) -> Engine:
    if name == "Watershed":
        return WatershedEngine(**params)
    spec = MODELS[name]
    if spec["kind"] == "fastsam":
        params.setdefault("artifact", FASTSAM_FILTER)
    return UltralyticsEngine(weights=spec["weights"], kind=spec["kind"], name=name, **params)


__all__ = ["MODELS", "Engine", "UltralyticsEngine", "WatershedEngine", "build_engine"]
