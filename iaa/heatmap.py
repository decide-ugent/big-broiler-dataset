"""Lower-triangle Viridis IAA heatmaps (Accuracy, Edit Score, F1@25)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Fixed 0–100 % scale (comparable across panels).
ZMIN_PCT = 0.0
ZMAX_PCT = 100.0

METRIC_KEYS = ("accuracy", "edit_score", "f1_25")

METRIC_COLORBAR_TITLES = {
    "accuracy": "Accuracy (%)",
    "edit_score": "Edit Score (%)",
    "f1_25": "F1@25 (%)",
}

_H_SPACING = 0.11
_CELL_TEXT_SIZE = 24
_AXIS_TICK_SIZE = 21
_COLORBAR_THICKNESS = 36
_COLORBAR_TICK_SIZE = 19
_COLORBAR_TITLE_SIZE = 23
_COLORBAR_LEN_FRAC = 0.86
_COLORBAR_Y_PAD = 0.045
_LAYOUT_TOP_PAD = 88
_LAYOUT_HEIGHT_EXTRA = 72
_MARGIN_L = 88
_MARGIN_R = 28
_MARGIN_T = 52
_MARGIN_B = 120


def _z_cell_is_masked(v: float) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _colorscale_viridis() -> List[List[Any]]:
    return pc.get_colorscale("Viridis")


def _mask_diagonal_for_colorscale(z_plot: List[List[float]]) -> List[List[float]]:
    return [
        [float("nan") if i == j else float(v) for j, v in enumerate(row)]
        for i, row in enumerate(z_plot)
    ]


def _diagonal_white_overlay(z_plot: List[List[float]]) -> List[List[float]]:
    out: List[List[float]] = []
    for i, row in enumerate(z_plot):
        r2: List[float] = []
        for j, v in enumerate(row):
            if i == j and not _z_cell_is_masked(float(v)):
                r2.append(1.0)
            else:
                r2.append(float("nan"))
        out.append(r2)
    return out


def _plotly_color_to_rgb(c: str) -> Tuple[float, float, float]:
    s = c.strip()
    if s.startswith("#") and len(s) >= 7:
        return float(int(s[1:3], 16)), float(int(s[2:4], 16)), float(int(s[4:6], 16))
    if (s.startswith("rgb(") or s.startswith("rgba(")) and s.endswith(")"):
        parts = [p.strip() for p in s[s.index("(") + 1 : -1].split(",")]
        if len(parts) >= 3:
            return float(parts[0]), float(parts[1]), float(parts[2])
    return 128.0, 128.0, 128.0


def _relative_luminance(r: float, g: float, b: float) -> float:
    def lin(x: float) -> float:
        x = x / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast_text_color(v: float, z_lo: float, z_hi: float) -> str:
    lo, hi = float(min(z_lo, z_hi)), float(max(z_lo, z_hi))
    u = 0.5 if hi - lo < 1e-9 else max(0.0, min(1.0, (float(v) - lo) / (hi - lo)))
    hx = pc.sample_colorscale("Viridis", [u])[0]
    r, g, b = _plotly_color_to_rgb(hx)
    return "rgba(252,252,255,0.98)" if _relative_luminance(r, g, b) < 0.52 else "rgba(16,16,22,0.98)"


def _colorbar_ticks(z_lo: float, z_hi: float) -> Tuple[List[float], List[str]]:
    lo = max(0.0, float(min(z_lo, z_hi)))
    hi = min(100.0, float(max(z_lo, z_hi)))
    if hi - lo < 1e-6:
        v = int(round(hi))
        return [float(hi)], [str(v)]
    n = 5
    ticks = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    ticks[0], ticks[-1] = lo, hi
    labs = [str(int(round(t))) for t in ticks]
    out_t, out_s = [ticks[0]], [labs[0]]
    for i in range(1, n - 1):
        if labs[i] != out_s[-1]:
            out_t.append(ticks[i])
            out_s.append(labs[i])
    if abs(out_t[-1] - ticks[-1]) > 1e-9:
        out_t.append(ticks[-1])
        out_s.append(labs[-1])
    return out_t, out_s


def _layout_domain(fig: go.Figure, col: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xname = "xaxis" if col == 1 else f"xaxis{col}"
    yname = "yaxis" if col == 1 else f"yaxis{col}"

    def _read(aname: str) -> Tuple[float, float]:
        axis = getattr(fig.layout, aname, None)
        dom = getattr(axis, "domain", None) if axis is not None else None
        if isinstance(dom, (list, tuple)) and len(dom) == 2 and dom[0] is not None:
            return (float(dom[0]), float(dom[1]))
        try:
            block = fig.to_plotly_json().get("layout", {}).get(aname, {})
            dom = block.get("domain")
            if isinstance(dom, (list, tuple)) and len(dom) == 2:
                return (float(dom[0]), float(dom[1]))
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
        return (0.0, 1.0)

    return _read(xname), _read(yname)


def _horizontal_colorbar(
    metric_key: str,
    x_domain: Tuple[float, float],
    y_domain: Tuple[float, float],
) -> Dict[str, Any]:
    xd0, xd1 = x_domain
    yd0, yd1 = y_domain
    xc = (xd0 + xd1) / 2.0
    y_cb = min(0.995, yd1 + _COLORBAR_Y_PAD)
    cb_len = max(0.14, (xd1 - xd0) * _COLORBAR_LEN_FRAC)
    cb_ticks, cb_text = _colorbar_ticks(ZMIN_PCT, ZMAX_PCT)
    return dict(
        orientation="h",
        x=xc,
        y=y_cb,
        xanchor="center",
        yanchor="bottom",
        xref="paper",
        yref="paper",
        len=cb_len,
        thickness=_COLORBAR_THICKNESS,
        title=dict(
            text=METRIC_COLORBAR_TITLES[metric_key],
            side="top",
            font=dict(color="rgba(28,32,48,0.95)", size=_COLORBAR_TITLE_SIZE),
        ),
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(55,55,70,0.35)",
        outlinewidth=1,
        tickmode="array",
        tickvals=cb_ticks,
        ticktext=cb_text,
        tickfont=dict(size=_COLORBAR_TICK_SIZE, color="rgba(28,32,48,0.9)"),
    )


def _add_cell_annotations(
    fig: go.Figure,
    z_plot: List[List[float]],
    x_labels: List[str],
    y_labels: List[str],
    subplot_col: int,
) -> None:
    xref = "x" if subplot_col == 1 else f"x{subplot_col}"
    yref = "y" if subplot_col == 1 else f"y{subplot_col}"
    for i, row in enumerate(z_plot):
        for j, val in enumerate(row):
            if _z_cell_is_masked(float(val)):
                continue
            tcol = (
                "rgba(16,16,22,0.98)"
                if i == j
                else _contrast_text_color(float(val), ZMIN_PCT, ZMAX_PCT)
            )
            fig.add_annotation(
                xref=xref,
                yref=yref,
                x=x_labels[j],
                y=y_labels[i],
                text=f"{float(val):.1f}",
                showarrow=False,
                font=dict(size=_CELL_TEXT_SIZE, color=tcol),
            )


def lower_triangle_z(
    labels: List[str],
    matrix: np.ndarray,
) -> Tuple[List[List[float]], List[List[str]]]:
    """Keep lower triangle + diagonal; upper triangle is NaN."""
    n = len(labels)
    z_plot: List[List[float]] = []
    text_plot: List[List[str]] = []
    for i in range(n):
        zr: List[float] = []
        tr: List[str] = []
        for j in range(n):
            if i < j:
                zr.append(float("nan"))
                tr.append("")
                continue
            v = matrix[i, j]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                zr.append(float("nan"))
                tr.append("")
            else:
                zr.append(float(v))
                tr.append(f"{float(v):.1f}")
        z_plot.append(zr)
        text_plot.append(tr)
    return z_plot, text_plot


def render_three_metric_heatmap(
    labels: List[str],
    matrices: Dict[str, np.ndarray],
    output_path: str,
) -> None:
    """One row of three lower-triangle heatmaps (Accuracy, Edit Score, F1@25)."""
    n_cols = len(METRIC_KEYS)
    fig = make_subplots(rows=1, cols=n_cols, horizontal_spacing=_H_SPACING)
    n = len(labels)
    hm_h = max(420, 72 * n + 120)
    per_panel_w = max(360, 72 * n + 140)
    colorscale = _colorscale_viridis()
    white_cs: List[List[Any]] = [[0.0, "rgb(255,255,255)"], [1.0, "rgb(255,255,255)"]]
    axis_clear = dict(
        showgrid=False,
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor="rgba(0,0,0,0.25)",
        mirror=False,
        ticks="outside",
    )

    triples: List[List[List[float]]] = []
    for mk in METRIC_KEYS:
        z_plot, _ = lower_triangle_z(labels, matrices[mk])
        triples.append(z_plot)
        z_colors = _mask_diagonal_for_colorscale(z_plot)
        col = METRIC_KEYS.index(mk) + 1
        fig.add_trace(
            go.Heatmap(
                z=z_colors,
                x=labels,
                y=labels,
                colorscale=colorscale,
                zmin=ZMIN_PCT,
                zmax=ZMAX_PCT,
                showscale=True,
                colorbar=dict(orientation="h", thickness=_COLORBAR_THICKNESS),
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Heatmap(
                z=_diagonal_white_overlay(z_plot),
                x=labels,
                y=labels,
                colorscale=white_cs,
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )

    fig.update_layout(
        height=hm_h + _LAYOUT_HEIGHT_EXTRA,
        width=min(7200, per_panel_w * n_cols + int(320 + 220 * _H_SPACING * max(0, n_cols - 1))),
        template=None,
        paper_bgcolor="white",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=_MARGIN_L, r=_MARGIN_R + 56, t=_MARGIN_T + _LAYOUT_TOP_PAD, b=_MARGIN_B),
    )
    for c in range(1, n_cols + 1):
        fig.update_xaxes(
            dict(
                side="bottom",
                tickangle=-35,
                automargin=True,
                tickfont=dict(size=_AXIS_TICK_SIZE, color="rgba(36,40,56,0.95)"),
                **axis_clear,
            ),
            row=1,
            col=c,
        )
        fig.update_yaxes(
            dict(
                autorange="reversed",
                automargin=True,
                tickfont=dict(size=_AXIS_TICK_SIZE, color="rgba(36,40,56,0.95)"),
                **axis_clear,
            ),
            row=1,
            col=c,
        )

    for i, mk in enumerate(METRIC_KEYS):
        c = i + 1
        xd, yd = _layout_domain(fig, c)
        fig.data[2 * i].update(colorbar=_horizontal_colorbar(mk, xd, yd))
        _add_cell_annotations(fig, triples[i], labels, labels, c)

    import os

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.write_image(output_path)
    print(f"Wrote {output_path}")
