"""Inter-annotator agreement heatmap for the holdout clips (video_id 92-101).

These ten clips are the only ones labelled by three concurrent annotators, so they
are the only place agreement can be measured. This script compares per-track action
segments from ``actions_annotator_1/2/3`` against one another and against the
released ``actions_ground`` column, then renders three lower-triangle heatmaps
(Accuracy, Edit Score, F1@25).

This measures agreement between annotators; it does NOT construct ground truth
(``actions_ground`` / ``postures_ground`` already exist in the CSVs).

Run from the repo root::

    python -m iaa.inter_annotator_agreement
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import config
import filename_utils
from iaa.heatmap import METRIC_KEYS, render_three_metric_heatmap
from iaa.metrics import DEFAULT_BG_CLASSES, compute_all_metrics


def _clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _holdout_csvs(annotations_dir):
    paths = []
    for path in sorted(glob.glob(os.path.join(annotations_dir, "*.csv"))):
        stem = filename_utils.stem_from_path(path)
        try:
            video_id = filename_utils.parse_stem(stem)["video_id"]
        except ValueError:
            continue
        if filename_utils.is_holdout(video_id):
            paths.append(path)
    return paths


def _source_columns(df):
    """Ordered (label, column) pairs present in df: annotators then ground."""
    sources = []
    for col in sorted(c for c in df.columns if c.startswith("actions_annotator_")):
        n = col.rsplit("_", 1)[1]
        sources.append((f"Annotator {n}", col))
    if "actions_ground" in df.columns:
        sources.append(("Ground Truth", "actions_ground"))
    return sources


def _segments_from_track(sub, label_col, bg_class):
    """Contiguous equal-label runs for one track, sorted by frame (endframe exclusive)."""
    sub = sub.sort_values("frame")
    segments = []
    cur_label = None
    start = None
    prev = None
    for frame, raw in zip(sub["frame"].values, sub[label_col].values):
        label = _clean(raw)
        if label is None or label in bg_class:
            label = None
        if label != cur_label:
            if cur_label is not None:
                segments.append({"activity": cur_label, "startframe": int(start), "endframe": int(prev) + 1})
            cur_label = label
            start = frame
        prev = frame
    if cur_label is not None:
        segments.append({"activity": cur_label, "startframe": int(start), "endframe": int(prev) + 1})
    return segments


def compute_agreement(annotations_dir):
    """Return (labels, dict metric_key -> symmetric n×n matrix)."""
    paths = _holdout_csvs(annotations_dir)
    if not paths:
        raise FileNotFoundError(
            f"No holdout CSVs (video_id {config.HOLDOUT_VIDEO_ID_MIN}-{config.HOLDOUT_VIDEO_ID_MAX}) "
            f"in {annotations_dir!r}"
        )

    source_labels = []
    for path in paths:
        for label, _col in _source_columns(pd.read_csv(path, nrows=1)):
            if label not in source_labels:
                source_labels.append(label)

    n = len(source_labels)
    accum = {k: [[[] for _ in range(n)] for _ in range(n)] for k in METRIC_KEYS}

    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        sources = dict(_source_columns(df))
        num_frames = int(df["frame"].max()) + 1
        for _track, sub in df.groupby("track"):
            segs = {}
            for lab in source_labels:
                if lab not in sources:
                    continue
                segs[lab] = _segments_from_track(sub, sources[lab], DEFAULT_BG_CLASSES)
            for i in range(n):
                for j in range(i + 1, n):
                    li, lj = source_labels[i], source_labels[j]
                    if li not in segs or lj not in segs:
                        continue
                    m = compute_all_metrics(segs[li], segs[lj], num_frames)
                    for k in METRIC_KEYS:
                        if m[k] is not None:
                            accum[k][i][j].append(m[k])
                            accum[k][j][i].append(m[k])

    matrices = {}
    for k in METRIC_KEYS:
        mat = np.full((n, n), np.nan, dtype=float)
        for i in range(n):
            mat[i, i] = 100.0
            for j in range(i + 1, n):
                vals = accum[k][i][j]
                if vals:
                    avg = round(float(np.mean(vals)), 1)
                    mat[i, j] = avg
                    mat[j, i] = avg
        matrices[k] = mat

    return source_labels, matrices


def main():
    parser = argparse.ArgumentParser(description="Inter-annotator agreement heatmap (holdout 092-101).")
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(config.OUTPUTS_DIR, "aggregated_action_combined_annotators_ground.png"),
    )
    args = parser.parse_args()

    labels, matrices = compute_agreement(args.annotations)

    for mk in METRIC_KEYS:
        print(f"\n{mk} (%):")
        header = "        " + "".join(f"{lab:>16}" for lab in labels)
        print(header)
        mat = matrices[mk]
        for i, lab in enumerate(labels):
            row = "".join(
                ("       -" if np.isnan(v) else f"{v:>16.1f}") for v in mat[i]
            )
            print(f"{lab:>14}{row}")

    render_three_metric_heatmap(labels, matrices, args.output)


if __name__ == "__main__":
    main()
