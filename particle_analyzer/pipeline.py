"""One function that turns an image into measurements: used by the app, the CLI and the tests."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import __version__
from .calibration import Calibration
from .engines.base import Engine
from .metrics import distribution_stats, measure_all
from .postprocess import split_border
from .types import AnalysisResult


@dataclass(frozen=True)
class AnalysisOptions:
    exclude_border: bool = True
    border_margin: int = 1
    ml_correction: bool = True  # Miles–Lantuéjoul weights in the statistics (only when excluding)
    weighting: str = "number"  # number | area | volume
    min_area_px: int = 0  # extra size floor applied to every engine (e.g. noise)


def analyze(bgr: np.ndarray, engine: Engine, calib: Calibration, opts: AnalysisOptions | None = None) -> AnalysisResult:
    opts = opts or AnalysisOptions()
    h, w = bgr.shape[:2]
    t0 = time.perf_counter()
    instances = engine.segment(bgr)
    seg_ms = (time.perf_counter() - t0) * 1000.0

    if opts.min_area_px:
        instances = [i for i in instances if i.area_px >= opts.min_area_px]
    excluded = []
    if opts.exclude_border:
        instances, excluded = split_border(instances, w, h, opts.border_margin)

    # Stable, readable IDs: top-to-bottom, left-to-right
    instances.sort(key=lambda i: (i.bbox[1] // 32, i.bbox[0]))
    table = measure_all(instances, calib, w, h)
    stats = distribution_stats(table, opts.weighting, ml_correction=opts.ml_correction and opts.exclude_border)
    stats["excluded_border"] = len(excluded)

    total_ms = (time.perf_counter() - t0) * 1000.0
    meta = {
        "version": __version__,
        "engine": engine.describe(),
        "calibration": {"unit": calib.unit, "units_per_px": calib.units_per_px},
        "options": opts.__dict__,
        "image_px": [w, h],
        "timing_ms": {"segmentation": round(seg_ms, 1), "total": round(total_ms, 1)},
    }
    return AnalysisResult(
        engine=engine.name,
        instances=instances,
        excluded=excluded,
        table=table,
        stats=stats,
        elapsed_ms=total_ms,
        image_shape=(h, w),
        meta=meta,
    )


def quality_warnings(result: AnalysisResult) -> list[str]:
    """Heuristic checks shown to the user next to the result."""
    warn = []
    df = result.table
    if result.stats["count"] == 0:
        warn.append("No particles found. Try another engine, a lower confidence, or check the polarity.")
        return warn
    conf = df["confidence"].dropna()
    if len(conf) and conf.mean() < 0.35:
        warn.append(f"Low mean confidence ({conf.mean():.2f}): the image may be unlike the training data.")
    if result.stats["count"] < 20:
        warn.append(
            f"Only {result.stats['count']} particles: D10/D90 are unreliable below ~20 (ISO 13322-1 recommends far more)."
        )
    if result.excluded and len(result.excluded) > 0.3 * (len(result.excluded) + result.stats["count"]):
        warn.append("Over 30% of particles touch the border: use a lower magnification or a larger field.")
    return warn


def compare(results: list[AnalysisResult], tol: float = 0.25) -> str | None:
    """Flag when engines disagree on D50 by more than `tol` (relative)."""
    d50 = [r.stats.get("d50") for r in results if r.stats.get("count")]
    if len(d50) >= 2 and max(d50) > (1 + tol) * min(d50):
        return f"Engines disagree on D50 by {100 * (max(d50) / min(d50) - 1):.0f}%. Inspect the overlays before trusting either."
    return None
