"""Batch analysis from the command line.

python -m particle_analyzer.cli images/*.tif --engine "Watershed" --scale 0.0435 --unit µm --out results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from . import report
from .calibration import Calibration
from .engines import MODELS, build_engine
from .image_io import crop_info_bar, load_image
from .pipeline import AnalysisOptions, analyze
from .viz import overlay


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Particle size analysis for microscopy images")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--engine", default=next(iter(MODELS)), choices=[*list(MODELS), "Watershed"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--unit", default="px", choices=["px", "nm", "µm", "um"])
    p.add_argument("--scale", type=float, default=1.0, help="physical units per pixel")
    p.add_argument("--crop-bottom", type=int, default=0, help="px to remove from the bottom (info bar)")
    p.add_argument("--weighting", default="number", choices=["number", "area", "volume"])
    p.add_argument("--keep-border", action="store_true", help="do not exclude border-touching particles")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args(argv)

    unit = "µm" if a.unit == "um" else a.unit
    calib = Calibration() if unit == "px" else Calibration(unit, a.scale)
    params = {} if a.engine == "Watershed" else {"conf": a.conf}
    engine = build_engine(a.engine, **params)
    opts = AnalysisOptions(exclude_border=not a.keep_border, weighting=a.weighting)
    a.out.mkdir(parents=True, exist_ok=True)

    summary, all_tables = [], []
    for path in a.images:
        raw = path.read_bytes()
        bgr = crop_info_bar(load_image(raw).bgr, a.crop_bottom)
        res = analyze(bgr, engine, calib, opts)
        (a.out / f"{path.stem}.csv").write_bytes(report.to_csv(res))
        (a.out / f"{path.stem}.json").write_bytes(report.to_json(res, raw, str(path)))
        cv2.imwrite(str(a.out / f"{path.stem}_overlay.png"), overlay(bgr, res))
        t = report.table_with_units(res)
        t.insert(0, "image", path.name)
        all_tables.append(t)
        summary.append(
            {
                "image": path.name,
                **{k: res.stats.get(k) for k in ("count", "d10", "d50", "d90", "span")},
                "ms": round(res.elapsed_ms),
            }
        )
        print(json.dumps(summary[-1], default=str))

    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    if all_tables:
        pd.concat(all_tables).to_csv(a.out / "all_particles.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
