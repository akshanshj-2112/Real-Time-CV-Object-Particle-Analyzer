"""Reproducible training: every hyper-parameter lives in a versioned YAML file.

python scripts/train.py configs/train_v2.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from ultralytics import YOLO


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    base = cfg.pop("model")
    model = YOLO(base)
    model.train(**cfg)
    # Report held-out numbers separately: validation was used to pick the best epoch.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    metrics = YOLO(best).val(data=cfg["data"], split="test", imgsz=cfg["imgsz"])
    print(
        f"TEST  mask mAP50={metrics.seg.map50:.3f}  mAP50-95={metrics.seg.map:.3f}  "
        f"P={metrics.seg.mp:.3f}  R={metrics.seg.mr:.3f}"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/train_v2.yaml")
