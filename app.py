"""Streamlit UI. All the analysis lives in `particle_analyzer`; this file only wires widgets to it."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from particle_analyzer import __version__, report
from particle_analyzer.calibration import Calibration
from particle_analyzer.engines import MODELS, build_engine
from particle_analyzer.image_io import crop_info_bar, load_image
from particle_analyzer.metrics import WEIGHTINGS
from particle_analyzer.pipeline import AnalysisOptions, analyze, compare, quality_warnings
from particle_analyzer.viz import overlay, psd_figure

st.set_page_config(page_title="Particle Size Analyzer", page_icon="🔬", layout="wide")
SAMPLES = Path(__file__).parent / "sample_images"
IMG_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]


# ----------------------------------------------------------------------------- cached work
@st.cache_resource(max_entries=1, show_spinner="Loading model…")
def get_ai_engine(name: str, params: tuple):
    return build_engine(name, **dict(params))


@st.cache_data(max_entries=24, show_spinner=False)
def run(image_bytes: bytes, crop_px: int, name: str, params: tuple, calib: Calibration, opts: AnalysisOptions):
    """Cached on (image, engine, params, calibration, options): moving an unrelated slider never re-runs inference."""
    bgr = crop_info_bar(load_image(image_bytes).bgr, crop_px)
    engine = build_engine(name, **dict(params)) if name == "Watershed" else get_ai_engine(name, params)
    return analyze(bgr, engine, calib, opts)


@st.cache_data(max_entries=8)
def decode(image_bytes: bytes):
    return load_image(image_bytes)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Image")
    samples = sorted(p.name for p in SAMPLES.glob("*") if p.suffix.lower().lstrip(".") in IMG_TYPES)
    upload = st.file_uploader("Upload a micrograph", type=IMG_TYPES)
    sample = st.selectbox(
        "…or pick a sample",
        samples,
        index=samples.index("bio_nano_1.jpg") if "bio_nano_1.jpg" in samples else 0,
        disabled=upload is not None,
    )
    crop_px = st.number_input(
        "Crop info bar from bottom (px)",
        0,
        2000,
        0,
        10,
        help="Remove the microscope's text/scale-bar strip before analysis.",
    )

    st.header("2 · Engines")
    engine_names = [*list(MODELS), "Watershed"]
    chosen = st.multiselect(
        "Run", engine_names, default=[engine_names[0], "Watershed"], help="Pick two or more to compare side by side."
    )
    params: dict[str, tuple] = {}
    for name in chosen:
        with st.expander(f"{name} settings"):
            if name == "Watershed":
                dark = st.selectbox(
                    "Background", ["Auto-detect", "Light (TEM)", "Dark (SEM / fluorescence)"], key="ws_bg"
                )
                params[name] = (
                    ("dark_background", None if dark == "Auto-detect" else dark.startswith("Dark")),
                    ("flatten_background", st.checkbox("Flatten uneven illumination", True, key="ws_flat")),
                    ("min_area_px", st.slider("Min area (px²)", 5, 1000, 50, 5, key="ws_min")),
                    (
                        "split_sensitivity",
                        st.slider(
                            "Split sensitivity",
                            0.05,
                            0.9,
                            0.5,
                            0.05,
                            key="ws_split",
                            help="Higher splits touching particles more aggressively; too high over-splits elongated ones.",
                        ),
                    ),
                )
            else:
                tiling = st.selectbox("Tiling", ["Auto", "1×1", "2×2", "3×3", "4×4"], key=f"{name}_grid")
                params[name] = (
                    ("conf", st.slider("Confidence", 0.10, 0.95, 0.25, 0.05, key=f"{name}_conf")),
                    ("grid", None if tiling == "Auto" else int(tiling[0])),
                )

    st.header("3 · Scale")
    unit = st.selectbox("Unit", ["px", "nm", "µm"])
    if unit == "px":
        calib = Calibration()
    else:
        c1, c2 = st.columns(2)
        bar_px = c1.number_input("Scale bar (px)", min_value=1.0, value=100.0)
        bar_val = c2.number_input(
            f"Scale bar ({unit})", min_value=1e-6, value=100.0 if unit == "nm" else 1.0, format="%g"
        )
        calib = Calibration.from_scale_bar(bar_px, bar_val, unit)
        st.caption(f"1 px = {calib.units_per_px:.5g} {unit}")

    st.header("4 · Statistics")
    exclude = st.checkbox("Exclude particles cut by the image border", True)
    ml = st.checkbox("Correct for border exclusion (Miles–Lantuéjoul)", True, disabled=not exclude)
    weighting = st.radio(
        "Distribution basis",
        WEIGHTINGS,
        horizontal=True,
        help="number = Q0 (image analysis); volume = Q3 (comparable with laser diffraction).",
    )
    log_x = st.checkbox("Log size axis", False)
    show_ids = st.checkbox("Show particle IDs", True)
    opts = AnalysisOptions(exclude_border=exclude, ml_correction=ml, weighting=weighting)
    st.caption(f"particle_analyzer v{__version__}")


# ----------------------------------------------------------------------------- main
st.title("🔬 Particle & Object Size Analyzer")
if upload is not None:
    image_bytes, source = upload.getvalue(), upload.name
else:
    image_bytes, source = (SAMPLES / sample).read_bytes(), sample
if not chosen:
    st.info("Choose at least one engine in the sidebar.")
    st.stop()

try:
    loaded = decode(image_bytes)
    bgr = crop_info_bar(loaded.bgr, int(crop_px))
except Exception as exc:  # bad file, crop too large, image too big
    st.error(f"Could not read the image: {exc}")
    st.stop()
for note in loaded.notes:
    st.caption(f"ℹ️ {note}")
st.caption(f"`{source}` · {bgr.shape[1]}×{bgr.shape[0]} px")

results = []
for name in chosen:
    with st.spinner(f"Running {name}…"):
        try:
            results.append(run(image_bytes, int(crop_px), name, params[name], calib, opts))
        except FileNotFoundError as exc:
            st.error(str(exc))
if not results:
    st.stop()

if msg := compare(results):
    st.warning(msg)

cols = st.columns(len(results))
for col, res in zip(cols, results, strict=False):
    with col:
        st.subheader(res.engine)
        st.image(cv2.cvtColor(overlay(bgr, res, labels=show_ids), cv2.COLOR_BGR2RGB), width="stretch")
        s = res.stats
        m = st.columns(4)
        m[0].metric("Count", s["count"])
        m[1].metric(f"D50 ({calib.unit})", f"{s['d50']:.3g}" if s["count"] else "—")
        m[2].metric("Span", f"{s['span']:.2f}" if s["count"] else "—")
        m[3].metric("Time", f"{res.elapsed_ms:.0f} ms")
        if s.get("excluded_border"):
            st.caption(f"{s['excluded_border']} border particle(s) excluded (grey outlines)")
        for w in quality_warnings(res):
            st.warning(w)
        st.plotly_chart(psd_figure(res, weighting, log_x), width="stretch", key=f"psd_{res.engine}")

st.divider()
st.subheader("Summary")
summary = pd.DataFrame(
    [
        {
            "engine": r.engine,
            **{
                k: r.stats.get(k)
                for k in ("count", "d10", "d50", "d90", "span", "mean", "d32", "mean_aspect_ratio", "mean_circularity")
            },
        }
        for r in results
    ]
)
st.dataframe(summary, width="stretch", hide_index=True)

for tab, res in zip(st.tabs([r.engine for r in results]), results, strict=False):
    with tab:
        st.dataframe(report.table_with_units(res), width="stretch", hide_index=True)
        stem = Path(source).stem
        c1, c2, c3 = st.columns(3)
        c1.download_button(
            "Particles (CSV)", report.to_csv(res), f"{stem}_{res.engine}.csv", "text/csv", key=f"csv_{res.engine}"
        )
        c2.download_button(
            "Run report (JSON)",
            report.to_json(res, image_bytes, source),
            f"{stem}_{res.engine}.json",
            "application/json",
            key=f"json_{res.engine}",
        )
        ok, png = cv2.imencode(".png", overlay(bgr, res, labels=show_ids))
        c3.download_button(
            "Overlay (PNG)", png.tobytes(), f"{stem}_{res.engine}.png", "image/png", key=f"png_{res.engine}"
        )
