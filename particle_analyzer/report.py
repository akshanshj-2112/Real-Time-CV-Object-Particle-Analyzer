"""Exports: per-particle CSV with units in the headers, plus a JSON run report for traceability."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from .types import AnalysisResult

LENGTH_COLS = ("d_eq", "perimeter", "feret_max", "feret_min")


def table_with_units(result: AnalysisResult):
    df = result.table.copy()
    unit = df.attrs.get("unit", "px")
    if unit == "px":  # calibrated columns would duplicate area_px / d_eq_px
        df = df.drop(columns=["area", "d_eq"])
    ren = {c: f"{c}_{unit}" for c in LENGTH_COLS if c in df}
    if "area" in df:
        ren["area"] = f"area_{unit}2"
    return df.rename(columns=ren)


def to_csv(result: AnalysisResult) -> bytes:
    return table_with_units(result).to_csv(index=False, float_format="%.6g").encode("utf-8")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def to_json(result: AnalysisResult, image_bytes: bytes | None = None, source: str = "") -> bytes:
    """Everything needed to reproduce the numbers: engine params, calibration, versions, image hash."""
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
        **result.meta,
        "stats": result.stats,
    }
    return json.dumps(_clean(report), indent=2, ensure_ascii=False).encode("utf-8")
