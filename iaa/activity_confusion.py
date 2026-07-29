"""Per-activity segment-confusion heatmaps (annotator vs ground truth).

Builds annotator-vs-ground confusion figures from the holdout CSVs
(``video_id`` 092-101). For each annotator (``actions_annotator_1/2/3``) vs the
fused ``actions_ground`` column we:

  1. Build per-track action segments (contiguous equal-label runs).
  2. Greedy-match predicted segments to GT at IoU >= 0.25 and accumulate a
     (pred_activity, gt_activity) confusion count over every track in every clip
     (same TP / FP / FN semantics as :func:`iaa.metrics.segmental_f1`).
  3. Column-normalize (each GT column sums to 100%).
  4. Render a Viridis heatmap; cell text = ``pct`` over ``(count)``.

Four PNGs are written to ``outputs/``: one per annotator plus a cell-wise mean
across annotators. *Running* is relabeled to *locomotion* before pooling.

Run from the repo root::

    python -m iaa.activity_confusion
"""

import argparse
import math
import os
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from iaa.heatmap import _colorscale_viridis, _contrast_text_color
from iaa.inter_annotator_agreement import (
    _holdout_csvs,
    _segments_from_track,
    _source_columns,
)
from iaa.metrics import (
    CONFUSION_FN_ROW_LABEL,
    CONFUSION_SEG_NO_MATCH_COL,
    DEFAULT_BG_CLASSES,
    accum_segment_tp_fp_fn_confusion,
)

FN = CONFUSION_FN_ROW_LABEL
NO = CONFUSION_SEG_NO_MATCH_COL

# Row/col ordering (common activity block first, then rarer ones, then the rest).
_ORDER_COMMON = (
    "Inactive",
    "Eat",
    "Explor_Forag",
    "Locomotion",
    "Out_Of_Sight",
    "Preening",
    "Sleeping",
    "Drink",
    "Panting",
    "Stretching",
    "Short_Leg_Move",
    "Feather_Pecking",
    "Scratching",
)
_ORDER_UNCOMMON = (
    "Defecating",
    "Disturbance",
    "Flapping",
    "Swallowing",
    "Sneezing",
    "Head_Shaking",
    "Neg_Interact",
    "Yawn",
)


def _activity_label_order(union):
    """Return (ordered activities, n_common). n_common = size of the common block."""
    cmn = [x for x in _ORDER_COMMON if x in union]
    unc = [x for x in _ORDER_UNCOMMON if x in union]
    pref = set(_ORDER_COMMON) | set(_ORDER_UNCOMMON)
    rest = sorted(union - pref)
    return cmn + unc + rest, len(cmn)


def _remap_running_to_locomotion(segments):
    """Relabel *running* (any case) as *locomotion* for confusion pooling."""
    out = []
    for s in segments:
        act = s.get("activity")
        if isinstance(act, str) and act.strip().lower() == "running":
            out.append({**s, "activity": "locomotion"})
        else:
            out.append(s)
    return out


def _pooled_confusion_counts(paths, pred_label, gt_label, iou_threshold, remap):
    """Pool segment confusion over every track in every holdout clip.

    Returns (row_labels, col_labels, counts, total)."""
    ctr = Counter()
    u_all = set()
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        sources = dict(_source_columns(df))
        if pred_label not in sources or gt_label not in sources:
            continue
        for _track, sub in df.groupby("track"):
            sa = _segments_from_track(sub, sources[pred_label], DEFAULT_BG_CLASSES)
            sb = _segments_from_track(sub, sources[gt_label], DEFAULT_BG_CLASSES)
            if remap:
                sa = _remap_running_to_locomotion(sa)
                sb = _remap_running_to_locomotion(sb)
            for s in sa:
                u_all.add(s["activity"])
            for s in sb:
                u_all.add(s["activity"])
            ctr += accum_segment_tp_fp_fn_confusion(sa, sb, iou_threshold, None)

    total = sum(ctr.values())
    if total <= 0:
        return [], [], [], 0

    row_labels = sorted(u_all)
    if any(la == FN for (la, _) in ctr):
        row_labels = row_labels + [FN]
    col_labels = sorted(u_all) + [NO]
    ri = {lab: i for i, lab in enumerate(row_labels)}
    ci = {lab: j for j, lab in enumerate(col_labels)}
    counts = [[0] * len(col_labels) for _ in range(len(row_labels))]
    for (la, lb), c in ctr.items():
        if la in ri and lb in ci:
            counts[ri[la]][ci[lb]] += c
    return row_labels, col_labels, counts, total


def _col_norm_pct(row_labels, col_labels, counts):
    """Column-normalized % (each GT column sums to 100)."""
    nrows, ncols = len(row_labels), len(col_labels)
    col_sums = [sum(counts[i][j] for i in range(nrows)) for j in range(ncols)]
    z = []
    for i in range(nrows):
        z.append(
            [
                (float("nan") if col_sums[j] <= 0 else 100.0 * counts[i][j] / col_sums[j])
                for j in range(ncols)
            ]
        )
    return z


def _reorder(row_labels, col_labels, z, counts):
    """Reorder rows/cols into the common->uncommon->rest layout; return split n_common."""
    act = {x for x in row_labels if x != FN} | {x for x in col_labels if x != NO}
    order, n_cmn = _activity_label_order(act)
    new_r = list(order) + ([FN] if FN in row_labels else [])
    new_c = list(order) + ([NO] if NO in col_labels else [])
    ri = {lab: i for i, lab in enumerate(row_labels)}
    ci = {lab: j for j, lab in enumerate(col_labels)}
    z2 = [[z[ri[rl]][ci[cl]] for cl in new_c] for rl in new_r]
    c2 = None
    if counts is not None:
        c2 = [[counts[ri[rl]][ci[cl]] for cl in new_c] for rl in new_r]
    n_act = len(order)
    split = n_cmn if 0 < n_cmn < n_act else None
    return new_r, new_c, z2, c2, split


def _mean_over_annotators(per_ann):
    """per_ann: list of (row_labels, col_labels, z). Cellwise mean of column-% over the union."""
    if not per_ann:
        return [], [], [], None
    row_u, col_u = set(), set()
    for r, c, _z in per_ann:
        row_u.update(r)
        col_u.update(c)
    act_union = (row_u | col_u) - {FN, NO}
    order, _n = _activity_label_order(act_union)
    row_labels = order + ([FN] if FN in row_u else [])
    col_labels = order + ([NO] if NO in col_u else [])
    z_mean = []
    for rl in row_labels:
        zrow = []
        for cl in col_labels:
            vals = []
            for r_ax, c_ax, z_m in per_ann:
                if rl in r_ax and cl in c_ax:
                    v = z_m[r_ax.index(rl)][c_ax.index(cl)]
                    if not (isinstance(v, float) and math.isnan(v)):
                        vals.append(v)
            zrow.append(float("nan") if not vals else sum(vals) / len(vals))
        z_mean.append(zrow)
    split = _activity_label_order(act_union)[1]
    split = split if 0 < split < len(order) else None
    return row_labels, col_labels, z_mean, split


def _max_finite(z):
    vals = [v for row in z for v in row if not (isinstance(v, float) and math.isnan(v))]
    return max(vals) if vals else None


def render_confusion_figure(
    row_labels,
    col_labels,
    z_pct,
    counts,
    output_path,
    *,
    colorbar_title,
    row_axis_title,
    col_axis_title="Ground truth",
    zmax=100.0,
    split_n_common=None,
    cell_font_size=13,
    integer_cells=True,
    skip_zero_cells=False,
):
    """Viridis confusion heatmap; cell text = pct (over count when provided)."""
    z_lo, z_hi = 0.0, float(zmax)
    colorscale = _colorscale_viridis()

    fig = go.Figure(
        data=go.Heatmap(
            z=z_pct,
            x=col_labels,
            y=row_labels,
            colorscale=colorscale,
            zmin=z_lo,
            zmax=z_hi,
            xgap=0,
            ygap=0,
            colorbar=dict(
                orientation="v",
                thickness=26,
                len=0.94,
                tickfont=dict(size=15, color="rgba(22,22,30,0.96)"),
                title=dict(
                    text=colorbar_title,
                    side="right",
                    font=dict(size=17, color="rgba(22,22,30,0.96)"),
                ),
            ),
            hoverinfo="skip",
        )
    )

    for i, row in enumerate(z_pct):
        for j, v in enumerate(row):
            if isinstance(v, float) and math.isnan(v):
                continue
            if counts is not None:
                cnt = counts[i][j]
                if cnt <= 0:
                    continue
                txt = f"{int(round(v))}<br>({cnt})" if integer_cells else f"{v:.1f}<br>({cnt})"
            else:
                if skip_zero_cells and integer_cells and int(round(v)) == 0:
                    continue
                txt = str(int(round(v))) if integer_cells else f"{v:.1f}"
            fig.add_annotation(
                x=col_labels[j],
                y=row_labels[i],
                text=txt,
                showarrow=False,
                font=dict(size=cell_font_size, color=_contrast_text_color(v, z_lo, z_hi)),
            )

    if split_n_common is not None:
        n_act_r = len(row_labels) - (1 if FN in row_labels else 0)
        n_act_c = len(col_labels) - (1 if NO in col_labels else 0)
        s = int(split_n_common)
        line_d = dict(color="rgba(255,255,255,0.9)", width=2.5)
        if 0 < s < n_act_r:
            fig.add_shape(
                type="line", xref="x", yref="y",
                x0=-0.5, y0=s - 0.5, x1=len(col_labels) - 0.5, y1=s - 0.5,
                line=line_d, layer="above",
            )
        if 0 < s < n_act_c:
            fig.add_shape(
                type="line", xref="x", yref="y",
                x0=s - 0.5, y0=-0.5, x1=s - 0.5, y1=len(row_labels) - 0.5,
                line=line_d, layer="above",
            )

    nlab = max(3, len(row_labels), len(col_labels))
    fig.update_layout(
        template=None,
        paper_bgcolor="white",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title=dict(text=col_axis_title, font=dict(size=18)),
            tickangle=-50,
            side="bottom",
            automargin=True,
            tickfont=dict(size=15),
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=row_axis_title, font=dict(size=18)),
            autorange="reversed",
            automargin=True,
            tickfont=dict(size=15),
            showgrid=False,
            zeroline=False,
        ),
        margin=dict(l=180, r=120, t=30, b=170),
        width=min(3200, 520 + 40 * nlab),
        height=1040,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.write_image(output_path)
    print(f"Wrote {output_path}")


def build_and_render(annotations_dir, out_dir, iou_threshold=0.25, remap=True):
    paths = _holdout_csvs(annotations_dir)
    if not paths:
        raise FileNotFoundError(
            f"No holdout CSVs (video_id {config.HOLDOUT_VIDEO_ID_MIN}-{config.HOLDOUT_VIDEO_ID_MAX}) "
            f"in {annotations_dir!r}"
        )

    # Ordered annotator source labels present anywhere.
    ann_labels = []
    for path in paths:
        for label, _col in _source_columns(pd.read_csv(path, nrows=1)):
            if label.startswith("Annotator") and label not in ann_labels:
                ann_labels.append(label)
    gt_label = "Ground Truth"
    iou_pct = int(round(iou_threshold * 100))

    per_ann = []
    for k, ann in enumerate(ann_labels, start=1):
        r, c, counts, total = _pooled_confusion_counts(paths, ann, gt_label, iou_threshold, remap)
        if total <= 0:
            print(f"[IAA] skip {ann} (no pooled segment events vs {gt_label})")
            continue
        z = _col_norm_pct(r, c, counts)
        r2, c2, z2, counts2, split = _reorder(r, c, z, counts)
        per_ann.append((r2, c2, z2))
        out_png = os.path.join(out_dir, f"activity_annotator{k}_vs_ground.png")
        render_confusion_figure(
            r2, c2, z2, counts2, out_png,
            colorbar_title=f"F1@{iou_pct}",
            row_axis_title=f"Annotator {k}",
            zmax=100.0,
            split_n_common=split,
            cell_font_size=12,
            integer_cells=True,
        )

    r_avg, c_avg, z_avg, split_avg = _mean_over_annotators(per_ann)
    if r_avg:
        zmax = _max_finite(z_avg)
        zmax = min(100.0, float(zmax)) if (zmax and zmax > 0) else 100.0
        out_png = os.path.join(out_dir, "activity_annotators_mean_vs_ground.png")
        render_confusion_figure(
            r_avg, c_avg, z_avg, None, out_png,
            colorbar_title=f"Mean F1@{iou_pct}% across annotators",
            row_axis_title="Mean Across Annotators",
            zmax=zmax,
            split_n_common=split_avg,
            cell_font_size=14,
            integer_cells=True,
            skip_zero_cells=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Per-activity segment-confusion heatmaps (annotator vs ground, holdout 092-101)."
    )
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.OUTPUTS_DIR,
    )
    parser.add_argument("--iou", type=float, default=0.25, help="Segment IoU match threshold.")
    parser.add_argument(
        "--no-remap-running",
        action="store_true",
        help="Do not relabel Running -> locomotion before pooling.",
    )
    args = parser.parse_args()
    build_and_render(
        args.annotations,
        args.output_dir,
        iou_threshold=args.iou,
        remap=not args.no_remap_running,
    )


if __name__ == "__main__":
    main()
