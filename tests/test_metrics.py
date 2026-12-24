import cv2
import numpy as np
import pytest

from particle_analyzer.calibration import Calibration
from particle_analyzer.metrics import distribution_stats, feret_diameters, measure_all, weighted_quantile
from particle_analyzer.types import Instance


def disc(r, size=200):
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), r, 1, -1)
    return Instance.from_mask(m), float(np.sqrt(4 * m.sum() / np.pi))


@pytest.mark.parametrize("r", [3, 5, 10, 40])
def test_equivalent_diameter_is_exact_for_small_and_large_discs(r):
    inst, true_d = disc(r)
    df = measure_all([inst], Calibration(), 200, 200)
    assert df.d_eq_px[0] == pytest.approx(true_d, rel=1e-3)  # old contourArea version was 17% low at r=3


@pytest.mark.parametrize("unit,scale", [("nm", 10.0), ("µm", 0.01)])
def test_statistics_use_calibrated_units(unit, scale):
    """Regression test: in v1, nm mode reported D50 in pixels."""
    inst, true_d = disc(40)
    df = measure_all([inst], Calibration(unit, scale), 200, 200)
    s = distribution_stats(df)
    assert s["unit"] == unit
    assert s["d50"] == pytest.approx(true_d * scale, rel=1e-3)
    assert df.attrs["unit"] == unit


def test_feret_of_rectangle():
    m = np.zeros((100, 100), np.uint8)
    m[40:50, 20:80] = 1  # 60 × 10 px
    fmax, fmin = feret_diameters(Instance.from_mask(m).contour)
    assert fmin == pytest.approx(10, abs=0.5)
    assert fmax == pytest.approx(np.hypot(60, 10), abs=1.0)


def test_circularity_and_aspect_ratio_of_disc():
    inst, _ = disc(40)
    row = measure_all([inst], Calibration(), 200, 200).iloc[0]
    assert row.aspect_ratio == pytest.approx(1.0, abs=0.05)
    assert row.circularity > 0.85


def test_weighted_quantile_matches_numpy_for_equal_weights():
    x = np.random.default_rng(1).lognormal(3, 0.4, 500)
    assert weighted_quantile(x, np.ones_like(x), 0.5) == pytest.approx(np.percentile(x, 50, method="hazen"))


def test_volume_weighting_shifts_d50_up():
    insts = [disc(r)[0] for r in (5, 5, 5, 5, 30)]
    df = measure_all(insts, Calibration(), 200, 200)
    assert distribution_stats(df, "volume")["d50"] > distribution_stats(df, "number")["d50"]


def test_calibration_rejects_bad_input():
    with pytest.raises(ValueError):
        Calibration("mm", 1.0)
    with pytest.raises(ValueError):
        Calibration.from_scale_bar(0, 1, "µm")


def test_empty_table():
    df = measure_all([], Calibration(), 10, 10)
    assert distribution_stats(df)["count"] == 0
