"""Overlays and interactive PSD charts."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .metrics import cumulative_curve
from .types import AnalysisResult

# Colour-blind-safe categorical palette (Okabe–Ito), in BGR for OpenCV
PALETTE_BGR = [
    (0, 159, 230),
    (233, 180, 86),
    (115, 158, 0),
    (66, 228, 240),
    (178, 114, 0),
    (0, 94, 213),
    (167, 121, 204),
]


def overlay(bgr: np.ndarray, result: AnalysisResult, alpha: float = 0.35, labels: bool = True) -> np.ndarray:
    """Filled translucent masks + outlines; border-excluded particles in grey."""
    h, w = bgr.shape[:2]
    fill = bgr.copy()
    lines = bgr.copy()
    scale = max(0.4, min(2.0, max(h, w) / 1000))
    thick = max(1, round(1.5 * scale))

    for inst in result.excluded:
        cv2.drawContours(lines, [inst.contour], -1, (150, 150, 150), thick, cv2.LINE_AA)
    for i, inst in enumerate(result.instances):
        color = PALETTE_BGR[i % len(PALETTE_BGR)]
        x, y, bw, bh = inst.bbox
        region = fill[y : y + bh, x : x + bw]
        region[inst.mask] = color
        cv2.drawContours(lines, [inst.contour], -1, color, thick, cv2.LINE_AA)

    out = cv2.addWeighted(fill, alpha, lines, 1 - alpha, 0)
    out[np.all(fill == bgr, axis=2)] = lines[np.all(fill == bgr, axis=2)]  # keep unfilled areas crisp
    if labels and len(result.instances) <= 400:
        for _, row in result.table.iterrows():
            org = (int(row.x) - int(8 * scale), int(row.y) + int(4 * scale))
            cv2.putText(
                out, str(int(row.id)), org, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (0, 0, 0), thick + 2, cv2.LINE_AA
            )
            cv2.putText(
                out, str(int(row.id)), org, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (255, 255, 255), thick, cv2.LINE_AA
            )
    return out


def psd_figure(result: AnalysisResult, weighting: str = "number", log_x: bool = False) -> go.Figure:
    """Histogram (left axis) + cumulative undersize curve (right axis) with D10/D50/D90 markers."""
    df: pd.DataFrame = result.table
    unit = df.attrs.get("unit", "px")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.add_annotation(text="No particles detected", showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        return fig

    d = df["d_eq"].to_numpy(float)
    edges = np.histogram_bin_edges(np.log10(d) if log_x else d, bins="fd")
    if len(edges) > 41:
        edges = np.linspace(edges[0], edges[-1], 41)
    if log_x:
        edges = 10**edges
    counts, edges = np.histogram(d, bins=edges)
    fig.add_bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts,
        width=np.diff(edges),
        name="Count",
        marker_color="#4C78A8",
        opacity=0.85,
        secondary_y=False,
        hovertemplate=f"%{{x:.3g}} {unit}<br>%{{y}} particles<extra></extra>",
    )
    cum = cumulative_curve(df, weighting, ml_correction=result.stats.get("ml_corrected", False))
    fig.add_scatter(
        x=cum["d"],
        y=cum["cum_pct"],
        mode="lines",
        line_shape="hv",
        name=f"Cumulative ({weighting})",
        line=dict(color="#E45756", width=2),
        secondary_y=True,
        hovertemplate=f"%{{y:.1f}}% below %{{x:.3g}} {unit}<extra></extra>",
    )
    for key, dash, pos, yshift in (
        ("d10", "dash", "top right", 0),
        ("d50", "solid", "top", 16),
        ("d90", "dot", "top left", 0),
    ):
        v = result.stats.get(key)
        if v is not None:
            fig.add_vline(
                x=v,
                line_dash=dash,
                line_color="#9AA0A6",
                annotation_text=f"{key.upper()} {v:.3g}",
                annotation_position=pos,
                annotation_yshift=yshift,
            )
    fig.update_xaxes(title_text=f"Equivalent circular diameter ({unit})", type="log" if log_x else "linear")
    fig.update_yaxes(title_text="Count", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", range=[0, 100], secondary_y=True, showgrid=False)
    fig.update_layout(
        height=400,
        margin=dict(l=10, r=10, t=55, b=72),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
        bargap=0,
    )
    return fig
