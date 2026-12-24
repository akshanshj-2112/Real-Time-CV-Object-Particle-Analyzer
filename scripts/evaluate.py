"""Measure what users care about: does the PSD match the ground truth?

Reads any YOLO-seg split (images/ + labels/ with polygons), e.g. the held-out test
split built by merge_datasets.py, and reports per image and per domain:

  * detection precision / recall / F1 at mask IoU ≥ 0.5
  * count error
  * relative error of D10 / D50 / D90 (GT sizes come from the annotated polygons)

    python scripts/evaluate.py datasets/multidomain_v2/test --engine "Multi-Domain v2 (YOLOv8s-seg)"
    python scripts/evaluate.py datasets/multidomain_v2/test --engine Watershed --out eval_ws.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from particle_analyzer.calibration import Calibration
from particle_analyzer.engines import MODELS, build_engine
from particle_analyzer.image_io import load_image
from particle_analyzer.metrics import distribution_stats, measure_all
from particle_analyzer.postprocess import mask_overlap, split_border
from particle_analyzer.types import Instance

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_gt(label_path: Path, w: int, h: int) -> list[Instance]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        vals = line.split()[1:]
        if len(vals) < 6:
            continue
        pts = (np.array(vals, float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        inst = Instance.from_mask(m)
        if inst is not None:
            out.append(inst)
    return out


def match(gt: list[Instance], pred: list[Instance], iou_thresh: float = 0.5) -> int:
    """Greedy one-to-one matching by mask IoU; returns the number of true positives."""
    pairs = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            inter = mask_overlap(g, p)
            if inter:
                iou = inter / (g.area_px + p.area_px - inter)
                if iou >= iou_thresh:
                    pairs.append((iou, i, j))
    used_g, used_p, tp = set(), set(), 0
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            tp += 1
    return tp


def rel_err(pred: float | None, true: float | None) -> float:
    if pred is None or true in (None, 0):
        return np.nan
    return (pred - true) / true


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path, help="folder containing images/ and labels/")
    ap.add_argument("--engine", default=next(iter(MODELS)), choices=[*list(MODELS), "Watershed"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=Path("eval_results.csv"))
    a = ap.parse_args()

    engine = build_engine(a.engine, **({} if a.engine == "Watershed" else {"conf": a.conf}))
    calib = Calibration()
    rows = []
    for img_path in sorted(p for p in (a.split / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
        bgr = load_image(img_path).bgr
        h, w = bgr.shape[:2]
        # Same border rule on both sides, so truncated particles don't count against either
        gt, _ = split_border(read_gt(a.split / "labels" / f"{img_path.stem}.txt", w, h), w, h)
        pred, _ = split_border(engine.segment(bgr), w, h)
        tp = match(gt, pred)
        sg = distribution_stats(measure_all(gt, calib, w, h))
        sp = distribution_stats(measure_all(pred, calib, w, h))
        rows.append(
            {
                "image": img_path.name,
                "domain": img_path.stem.split("_")[0],
                "gt_n": len(gt),
                "pred_n": len(pred),
                "tp": tp,
                "precision": tp / len(pred) if pred else np.nan,
                "recall": tp / len(gt) if gt else np.nan,
                "count_err": rel_err(len(pred), len(gt)),
                **{f"{k}_err": rel_err(sp.get(k), sg.get(k)) for k in ("d10", "d50", "d90")},
            }
        )
        print(f"{img_path.name}: gt={len(gt)} pred={len(pred)} tp={tp}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)

    def agg(g: pd.DataFrame) -> pd.Series:
        tp, gt_n, pred_n = g.tp.sum(), g.gt_n.sum(), g.pred_n.sum()
        p, r = tp / max(pred_n, 1), tp / max(gt_n, 1)
        return pd.Series(
            {
                "images": len(g),
                "precision": p,
                "recall": r,
                "f1": 2 * p * r / max(p + r, 1e-9),
                "median |count err|": g.count_err.abs().median(),
                "median |D50 err|": g.d50_err.abs().median(),
                "median |D90 err|": g.d90_err.abs().median(),
            }
        )

    summary = pd.concat([df.groupby("domain").apply(agg, include_groups=False), agg(df).to_frame("ALL").T])
    print(f"\nEngine: {a.engine}\n")
    print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
