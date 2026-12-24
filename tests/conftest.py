import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEIGHTS = ROOT / "models" / "multidomain_v2_yolov8s_seg.pt"


def pytest_collection_modifyitems(config, items):
    """Skip model tests when weights or ultralytics are unavailable (e.g. a minimal CI runner)."""
    try:
        import ultralytics  # noqa: F401

        have = WEIGHTS.exists()
    except ImportError:
        have = False
    if not have:
        skip = pytest.mark.skip(reason="model weights / ultralytics not available")
        for item in items:
            if "model" in item.keywords:
                item.add_marker(skip)
