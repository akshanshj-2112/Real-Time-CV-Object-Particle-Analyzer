"""Smoke test: the Streamlit app runs end to end without raising."""

import pytest
from streamlit.testing.v1 import AppTest

from .conftest import ROOT


@pytest.mark.model
def test_app_runs_with_defaults():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception
    assert any(m.label == "Count" for m in at.metric)
