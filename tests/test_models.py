"""Slow tests that load real weights. Run with: pytest -m model"""

import numpy as np
import pytest

from particle_analyzer.calibration import Calibration
from particle_analyzer.engines import build_engine
from particle_analyzer.image_io import load_image
from particle_analyzer.pipeline import analyze

from .conftest import ROOT

pytestmark = pytest.mark.model


def test_yolo_on_tem_sample_matches_baseline():
    """Golden test: catches silent regressions after a model or code change."""
    img = load_image(ROOT / "sample_images" / "bio_nano_1.jpg").bgr
    res = analyze(img, build_engine("Multi-Domain v2 (YOLOv8s-seg)"), Calibration())
    assert 26 <= res.stats["count"] <= 32
    assert res.stats["d50"] == pytest.approx(59.8, rel=0.05)
    assert np.nanmean(res.table.confidence) > 0.85


def test_imgsz_is_read_from_checkpoint():
    assert build_engine("Multi-Domain v2 (YOLOv8s-seg)").imgsz == 960
