from pathlib import Path
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.metrics import compute_distribution_stats, compute_particle_metrics, results_to_dataframe

st.set_page_config(
    page_title="Particle & Object Size Analyzer",
    page_icon="🔬",
    layout="wide",
)

DEFAULT_YOLO_MODEL = "models/bionano_yolov8n_seg.pt"


def _filter_border_contours(contours: list[np.ndarray], shape: tuple[int, ...]) -> tuple[list[np.ndarray], int]:
    """Remove contours that touch the outer image boundary (ISO 13322-1 border-truncation guard)."""
    height, width = shape[:2]
    kept = []
    removed = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        touches_border = (x <= 1) or (y <= 1) or ((x + w) >= (width - 1)) or ((y + h) >= (height - 1))
        if touches_border:
            removed += 1
        else:
            kept.append(cnt)
    return kept, removed


def _build_records_from_contours(
    contours: list[np.ndarray],
    pixel_to_unit: float,
    source_label: str,
    scores: list[float] | None = None,
) -> list[dict]:
    """Compute particle metrics using src/metrics.py."""
    records = []
    for idx, cnt in enumerate(contours, start=1):
        m = compute_particle_metrics(cnt, pixel_to_micron=pixel_to_unit)
        m["id"] = idx
        m["method"] = source_label
        if scores is not None and idx - 1 < len(scores):
            m["confidence"] = round(float(scores[idx - 1]), 3)
        records.append(m)
    return records


def _annotate_contours(
    base_img: np.ndarray,
    contours: list[np.ndarray],
    scores: list[float] | None = None,
) -> np.ndarray:
    """Render clean, readable outlines and IDs scaled to image resolution."""
    annotated = base_img.copy()
    img_h, img_w = annotated.shape[:2]
    scale_factor = max(0.45, min(2.2, max(img_h, img_w) / 900.0))
    thickness = max(2, int(round(2 * scale_factor)))
    font_scale = round(0.45 * scale_factor, 2)

    rng = np.random.default_rng(42)
    for idx, cnt in enumerate(contours, start=1):
        color = tuple(int(c) for c in rng.integers(50, 235, size=3))
        cv2.drawContours(annotated, [cnt], -1, color, thickness)

        m = cv2.moments(cnt)
        if m["m00"] != 0:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            text = f"#{idx} ({scores[idx - 1]:.2f})" if scores is not None and idx - 1 < len(scores) else f"#{idx}"
            tx = max(6, min(cx - 18, img_w - 85))
            ty = max(18, min(cy + 5, img_h - 10))
            cv2.putText(
                annotated,
                text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 255, 255),
                max(1, int(round(1.2 * scale_factor))),
                cv2.LINE_AA,
            )
    return annotated


def run_watershed_pipeline(
    img_bgr: np.ndarray,
    pixel_to_unit: float,
    unit_label: str,
    invert_bg: bool,
    exclude_border: bool,
    min_area: int = 50,
    dist_thresh: float = 0.25,
) -> tuple[np.ndarray, dict, dict, int]:
    """Run tunable classical marker-controlled watershed."""
    t0 = time.perf_counter()
    work_img = cv2.bitwise_not(img_bgr) if invert_bg else img_bgr

    gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist.max()) if dist.size > 0 else 0.0
    if max_dist > 0:
        _, sure_fg = cv2.threshold(dist, dist_thresh * max_dist, 255, 0)
        sure_fg = np.uint8(sure_fg)
    else:
        sure_fg = np.zeros_like(opening)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(work_img.copy(), markers)

    contours: list[np.ndarray] = []
    for label in np.unique(markers):
        if label <= 1:
            continue
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[markers == label] = 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(largest) >= min_area:
                contours.append(largest)

    removed = 0
    if exclude_border and contours:
        contours, removed = _filter_border_contours(contours, img_bgr.shape)

    records = _build_records_from_contours(contours, pixel_to_unit, "Watershed")
    df = results_to_dataframe(records)
    stats = compute_distribution_stats(df, unit=unit_label)
    annotated = _annotate_contours(img_bgr, contours)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return annotated, {"df": df, "stats": stats, "elapsed_ms": elapsed_ms}, stats, removed


@st.cache_resource
def load_yolo_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


def run_yolo_pipeline(
    img_bgr: np.ndarray,
    model_path: str,
    conf: float,
    pixel_to_unit: float,
    unit_label: str,
    exclude_border: bool,
) -> tuple[np.ndarray, dict, int]:
    """Run cached fine-tuned YOLO segmentation with optional border filtering."""
    model = load_yolo_model(model_path)
    t0 = time.perf_counter()
    preds = model.predict(img_bgr, conf=conf, verbose=False)[0]

    contours: list[np.ndarray] = []
    scores: list[float] = []
    h, w = img_bgr.shape[:2]

    if preds.masks is not None and preds.masks.data is not None:
        masks_np = preds.masks.data.cpu().numpy()
        confs_np = preds.boxes.conf.cpu().numpy() if preds.boxes is not None else np.ones(len(masks_np))
        for mask_arr, score in zip(masks_np, confs_np):
            mask_u8 = (mask_arr > 0.5).astype(np.uint8) * 255
            mask_resized = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(largest) > 5:
                    contours.append(largest)
                    scores.append(float(score))

    removed = 0
    if exclude_border and contours:
        filtered_cnts, filtered_scores = [], []
        for cnt, sc in zip(contours, scores):
            x, y, bw, bh = cv2.boundingRect(cnt)
            touches = (x <= 1) or (y <= 1) or ((x + bw) >= (w - 1)) or ((y + bh) >= (h - 1))
            if touches:
                removed += 1
            else:
                filtered_cnts.append(cnt)
                filtered_scores.append(sc)
        contours, scores = filtered_cnts, filtered_scores

    records = _build_records_from_contours(contours, pixel_to_unit, "YOLOv8-seg", scores=scores)
    df = results_to_dataframe(records)
    stats = compute_distribution_stats(df, unit=unit_label)
    annotated = _annotate_contours(img_bgr, contours, scores=scores)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return annotated, {"df": df, "stats": stats, "elapsed_ms": elapsed_ms}, removed


def plot_psd_histogram(df: pd.DataFrame, stats: dict, unit_label: str):
    """Plot equivalent diameter distribution with D10, D50, and D90 markers."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    if df.empty or "eq_diameter_um" not in df.columns:
        ax.text(0.5, 0.5, "No particles detected", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig

    vals = df["eq_diameter_um"].dropna()
    ax.hist(vals, bins=min(15, max(5, len(vals) // 2 + 1)), edgecolor="black", alpha=0.75)

    for key, prefix, ls in [
        ("d10", "D10", "--"),
        ("d50", "D50", "-"),
        ("d90", "D90", ":"),
    ]:
        val = stats.get(key)
        if val is not None:
            ax.axvline(val, linestyle=ls, linewidth=1.6, label=f"{prefix} ({val:.1f})")

    ax.set_title(f"Particle Size Distribution ({unit_label})")
    ax.set_xlabel(f"Equivalent Diameter ({unit_label})")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _format_metric(val) -> str:
    return f"{val:.2f}" if val is not None else "—"


# --- Sidebar Controls ---
st.title("🔬 Real-Time CV Object & Particle Size Analyzer")
st.caption(
    "Compare classical Marker-Controlled Watershed against fine-tuned YOLOv8-seg "
    "with physical scale calibration and PSD metrics."
)

with st.sidebar:
    st.header("1. Input Image")
    sample_dir = Path("sample_images")
    sample_files = sorted(
        [
            p.name
            for p in sample_dir.glob("*.*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            and not p.name.startswith("output_")
        ]
    )
    selected_sample = st.selectbox("Sample image", options=["(Upload custom image)"] + sample_files)
    uploaded_file = st.file_uploader("Or upload an image", type=["png", "jpg", "jpeg", "tif", "tiff"])

    st.header("2. Engine & Thresholds")
    engine = st.radio(
        "Segmentation method",
        options=["Fine-Tuned YOLOv8-seg", "Classical Watershed", "Side-by-Side Comparison"],
        index=2,
    )
    model_path = st.text_input("YOLO weights path", value=DEFAULT_YOLO_MODEL)
    conf_thresh = st.slider("YOLO confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    invert_bg = st.checkbox("Invert contrast for Watershed (dark/bright flip)", value=False)
    ws_min_area = st.slider("Watershed min area (px²)", min_value=10, max_value=1000, value=50, step=10)
    ws_dist_thresh = st.slider("Watershed split sensitivity", min_value=0.05, max_value=0.80, value=0.25, step=0.05)

    st.header("3. Scale & Filtering")
    unit_label = st.selectbox("Size unit", options=["px", "nm", "um"], index=0)
    if unit_label == "px":
        pixel_to_unit = 1.0
        st.caption("1 unit = 1 pixel (uncalibrated)")
    else:
        scale_px = st.number_input("Scale bar length (pixels)", min_value=1.0, value=100.0, step=1.0)
        scale_real = st.number_input(
            f"Known scale bar value ({unit_label})",
            min_value=0.001,
            value=100.0 if unit_label == "nm" else 1.0,
            step=1.0,
        )
        pixel_to_unit = float(scale_real / scale_px)
        st.caption(f"Calibration: 1 px = {pixel_to_unit:.5f} {unit_label}")

    exclude_border = st.checkbox("Exclude border-touching particles (ISO 13322-1)", value=True)


# --- Load Image ---
img_bgr = None
source_name = ""

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    source_name = uploaded_file.name
elif selected_sample != "(Upload custom image)":
    sample_path = sample_dir / selected_sample
    img_bgr = cv2.imread(str(sample_path))
    source_name = selected_sample

if img_bgr is None:
    st.info("Select a sample image in the sidebar or upload a microscopy image to begin.")
    st.stop()


# --- Run Selected Engine(s) ---
if engine in ("Fine-Tuned YOLOv8-seg", "Side-by-Side Comparison"):
    if not Path(model_path).exists():
        st.error(f"YOLO model file not found at `{model_path}`.")
        st.stop()
    yolo_annotated, yolo_out, yolo_removed = run_yolo_pipeline(
        img_bgr, model_path, conf_thresh, pixel_to_unit, unit_label, exclude_border
    )
    yolo_df = yolo_out["df"]
    yolo_stats = yolo_out["stats"]

    if not yolo_df.empty and "confidence" in yolo_df.columns and float(yolo_df["confidence"].mean()) < 0.60:
        st.warning(
            f"Low average YOLO confidence ({yolo_df['confidence'].mean():.2f}). "
            "This image may differ from the training domain (dark spheres on light TEM)—try Classical Watershed "
            "or check Side-by-Side Comparison."
        )

if engine in ("Classical Watershed", "Side-by-Side Comparison"):
    ws_annotated, ws_out, ws_stats, ws_removed = run_watershed_pipeline(
        img_bgr,
        pixel_to_unit,
        unit_label,
        invert_bg,
        exclude_border,
        min_area=ws_min_area,
        dist_thresh=ws_dist_thresh,
    )
    ws_df = ws_out["df"]


# --- Render Results ---
st.subheader(f"Results — `{source_name}` ({img_bgr.shape[1]}×{img_bgr.shape[0]} px)")

if engine == "Side-by-Side Comparison":
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### Fine-Tuned YOLOv8-seg")
        st.image(cv2.cvtColor(yolo_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Count", yolo_stats.get("count", 0))
        m2.metric(f"D50 ({unit_label})", _format_metric(yolo_stats.get("d50")))
        m3.metric("Time", f"{yolo_out['elapsed_ms']:.1f} ms")
        if exclude_border and yolo_removed > 0:
            st.caption(f"Excluded {yolo_removed} border-touching particle(s).")

    with col_r:
        st.markdown("### Classical Watershed")
        st.image(cv2.cvtColor(ws_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Count", ws_stats.get("count", 0))
        m2.metric(f"D50 ({unit_label})", _format_metric(ws_stats.get("d50")))
        m3.metric("Time", f"{ws_out['elapsed_ms']:.1f} ms")
        if exclude_border and ws_removed > 0:
            st.caption(f"Excluded {ws_removed} border-touching particle(s).")

    st.divider()
    c_hist1, c_hist2 = st.columns(2)
    with c_hist1:
        st.pyplot(plot_psd_histogram(yolo_df, yolo_stats, unit_label))
    with c_hist2:
        st.pyplot(plot_psd_histogram(ws_df, ws_stats, unit_label))

    tab_yolo, tab_ws = st.tabs(["YOLOv8-seg Measurements", "Watershed Measurements"])
    with tab_yolo:
        st.dataframe(yolo_df, use_container_width=True)
        if not yolo_df.empty:
            st.download_button(
                "Download YOLO Metrics CSV",
                data=yolo_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(source_name).stem}_yolo_metrics.csv",
                mime="text/csv",
            )
    with tab_ws:
        st.dataframe(ws_df, use_container_width=True)
        if not ws_df.empty:
            st.download_button(
                "Download Watershed Metrics CSV",
                data=ws_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(source_name).stem}_watershed_metrics.csv",
                mime="text/csv",
            )

elif engine == "Fine-Tuned YOLOv8-seg":
    col_img, col_chart = st.columns([1.2, 1])
    with col_img:
        st.image(cv2.cvtColor(yolo_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_chart:
        st.pyplot(plot_psd_histogram(yolo_df, yolo_stats, unit_label))
        st.json(yolo_stats)
    if exclude_border and yolo_removed > 0:
        st.caption(f"Excluded {yolo_removed} border-touching particle(s).")
    st.dataframe(yolo_df, use_container_width=True)
    if not yolo_df.empty:
        st.download_button(
            "Download Metrics CSV",
            data=yolo_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{Path(source_name).stem}_yolo_metrics.csv",
            mime="text/csv",
        )

else:  # Classical Watershed
    col_img, col_chart = st.columns([1.2, 1])
    with col_img:
        st.image(cv2.cvtColor(ws_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_chart:
        st.pyplot(plot_psd_histogram(ws_df, ws_stats, unit_label))
        st.json(ws_stats)
    if exclude_border and ws_removed > 0:
        st.caption(f"Excluded {ws_removed} border-touching particle(s).")
    st.dataframe(ws_df, use_container_width=True)
    if not ws_df.empty:
        st.download_button(
            "Download Metrics CSV",
            data=ws_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{Path(source_name).stem}_watershed_metrics.csv",
            mime="text/csv",
        )