import numpy as np
import pytest

from particle_analyzer.calibration import Calibration
from particle_analyzer.engines.watershed import WatershedEngine
from particle_analyzer.pipeline import AnalysisOptions, analyze
from particle_analyzer.synthetic import discs


@pytest.mark.parametrize("dark_on_light", [True, False])
def test_finds_every_separate_disc_in_both_polarities(dark_on_light):
    img, masks, diams = discs(n=20, dark_on_light=dark_on_light, seed=3)
    res = analyze(img, WatershedEngine(min_area_px=20), Calibration(), AnalysisOptions(ml_correction=False))
    assert res.stats["count"] == len(masks)
    assert res.stats["d50"] == pytest.approx(np.median(diams), rel=0.08)


def test_splits_touching_pairs():
    img, masks, _ = discs(n=16, touching=True, radius_range=(15, 30), seed=5)
    res = analyze(img, WatershedEngine(min_area_px=20), Calibration(), AnalysisOptions(ml_correction=False))
    assert res.stats["count"] >= 0.9 * len(masks)


def test_small_particles_next_to_large_ones_are_kept():
    """v1 seeded against the global max distance and dropped discs < 25% of the largest radius."""
    img, masks, _ = discs(n=20, radius_range=(5, 45), seed=11)
    res = analyze(img, WatershedEngine(min_area_px=20), Calibration(), AnalysisOptions(ml_correction=False))
    assert res.stats["count"] == len(masks)
