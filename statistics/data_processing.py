import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from tqdm import tqdm

import config
import filename_utils

# Holdout (IAA) clips: Setup 2, manually tracked in CVAT, three concurrent
# annotators. video_id range comes from config; everything else is derived from
# the filename stem and the annotation CSVs (no side files).
HOLDOUT_VIDEO_ID_MIN = config.HOLDOUT_VIDEO_ID_MIN
HOLDOUT_VIDEO_ID_MAX = config.HOLDOUT_VIDEO_ID_MAX

# Same activity filter / merges as main.py `overall_stats` (for total_bb_instances_video).
ACTIVITIES_TO_INCLUDE_BB = {
    "Locomotion": 0,
    "Eat": 0,
    "Drink": 0,
    "Preening": 0,
    "Scratching": 0,
    "Stretching": 0,
    "Explor_Forag": 0,
    "Feather_Pecking": 0,
    "Flapping": 0,
    "Defecating": 0,
    "Swallowing": 0,
    "Disturbance": 0,
    "Out_Of_Sight": 0,
    "Short_Leg_Move": 0,
    "Panting": 0,
    "Dust_Bathing": 0,
    "Sneezing": 0,
    "Shaking": 0,
    "Standing": 0,
    "Sitting": 0,
    "Lying": 0,
    "Inactive": 0,
    "Sleeping": 0,
    "Body_Shaking": 0,
    "Head_Shaking": 0,
    "Resting": 0,
}

ACTIVITY_TRANSLATION_BB = {
    "Body_Shaking": "Shaking",
    # "Head_Shaking": "Sneezing",
    "Resting": "Inactive",
}

# Merges / exclusions for unique-class counts and the Plotly per-setup label tables.
DATASET_SUMMARY_CLASS_TRANSLATION = {
    "Aggression": "Neg_Interact",
    "Body_Shaking": "Shaking",
    "Resting": "Inactive",
    "Running": "Locomotion",
}
DATASET_SUMMARY_CLASS_IGNORE = frozenset({"Video_Problem", "Other"})


def _unique_labels_for_dataset_summary_table(labels) -> set:
    """Apply ``DATASET_SUMMARY_CLASS_*`` merges and drops (LaTeX summary + Plotly tables)."""
    out: set = set()
    for x in labels or []:
        if not x:
            continue
        s = str(x).strip()
        if not s or s in DATASET_SUMMARY_CLASS_IGNORE:
            continue
        out.add(DATASET_SUMMARY_CLASS_TRANSLATION.get(s, s))
    return out


def compute_total_bb_instances_video(
    activity_instances, number_of_df_rows: Optional[int] = None
) -> int:
    """
    Per video: prefer explicit CSV row count (one row = one bounding box) when available.
    Otherwise sum run-lengths for ``activities_included`` in activity_instances.
    """
    if number_of_df_rows is not None:
        return int(number_of_df_rows)
    merged = {}
    for activity, instances in (activity_instances or {}).items():
        if activity not in ACTIVITIES_TO_INCLUDE_BB:
            continue
        new_activity = ACTIVITY_TRANSLATION_BB.get(activity, activity)
        merged[new_activity] = merged.get(new_activity, 0) + sum(instances)
    return int(sum(merged.values()))


def normalized_way_of_tracking_int_from_raw(way_of_tracking_raw):
    """
    Filename token for way of tracking: 0 = automated, 1 = manually tracked.
    """
    token = str(way_of_tracking_raw).strip()
    try:
        w = int(float(token))
    except (TypeError, ValueError):
        w = 0
    return w if w in (0, 1) else 0


def normalized_way_of_tracking_from_stats(stats):
    """Read way_of_tracking from a stats dict (pickle); default 0 if missing."""
    if stats is None:
        return 0
    return normalized_way_of_tracking_int_from_raw(stats.get("way_of_tracking", 0))


def enrich_statistics_with_bb_video_totals(statistics_per_video):
    """
    Add total_bb_instances_video to each video dict when missing (older pickles).
    Sets way_of_tracking to 0 when missing; re-run generate_statistics from CSVs
    for correct 0/1 flags from filenames.
    Returns the number of videos updated.
    """
    updated = 0
    for _video_id, stats in statistics_per_video.items():
        if stats.get("total_bb_instances_video") is not None:
            continue
        stats["total_bb_instances_video"] = compute_total_bb_instances_video(
            stats.get("activity_instances"),
            stats.get("number_of_df_rows"),
        )
        updated += 1
    way_updated = 0
    for _video_id, stats in statistics_per_video.items():
        if "way_of_tracking" in stats and stats.get("way_of_tracking") is not None:
            continue
        stats["way_of_tracking"] = 0
        way_updated += 1
    return updated, way_updated


def _norm_ground_label(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _run_lengths_sorted_frames(activity_frames):
    if len(activity_frames) == 0:
        return []
    out = []
    cur = 1
    for i in range(1, len(activity_frames)):
        if activity_frames[i] == activity_frames[i - 1] + 1:
            cur += 1
        else:
            out.append(cur)
            cur = 1
    out.append(cur)
    return out


_RE_ANN_ACT = re.compile(r"^actions_annotator_(\d+)$")
_RE_ANN_POS = re.compile(r"^postures_annotator_(\d+)$")


def discover_annotator_label_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Column names for actions_annotator_* and postures_annotator_* (any integer suffix)."""
    a_cols = sorted(
        c for c in df.columns if isinstance(c, str) and _RE_ANN_ACT.match(c)
    )
    p_cols = sorted(
        c for c in df.columns if isinstance(c, str) and _RE_ANN_POS.match(c)
    )
    return a_cols, p_cols


def _video_id_numeric_from_stats(st: dict) -> int:
    v = st.get("video_id_int")
    if v is not None:
        try:
            return int(v)
        except (TypeError, ValueError):
            pass
    try:
        return int(str(st.get("video_id", "")).strip())
    except (TypeError, ValueError):
        return -1


def setup_bucket_id_from_stats(st: dict) -> int:
    """
    Map one video's stats to a summary column: 1=Setup1, 2=S2a auto, 3=S2b manual,
    4=S2c IAA, 5=Setup3, 0=unknown. Same rules as `build_latex_dataset_summary`.
    """
    su = str(st.get("setup_id", "")).strip()
    w = normalized_way_of_tracking_int_from_raw(st.get("way_of_tracking", 0))
    vidn = _video_id_numeric_from_stats(st)
    if su == "1":
        return 1
    if su == "3":
        return 5
    if su == "2":
        if w == 1 and HOLDOUT_VIDEO_ID_MIN <= vidn <= HOLDOUT_VIDEO_ID_MAX:
            return 4
        if w == 0:
            return 2
        if w == 1:
            return 3
        return 2
    return 0


def aggregate_ground_class_sets_by_setup(statistics_per_video: dict):
    """
    Returns (uact, upos) dicts keyed by 1..5,0 as in ``setup_bucket_id_from_stats``.
    Labels match the dataset-summary rules: ``DATASET_SUMMARY_CLASS_TRANSLATION`` and
    ``DATASET_SUMMARY_CLASS_IGNORE``.
    """
    uact: Dict[int, set] = {1: set(), 2: set(), 3: set(), 4: set(), 5: set(), 0: set()}
    upos: Dict[int, set] = {1: set(), 2: set(), 3: set(), 4: set(), 5: set(), 0: set()}
    for st in statistics_per_video.values():
        b = setup_bucket_id_from_stats(st)
        oa = _unique_labels_for_dataset_summary_table(st.get("unique_action_labels_ground"))
        op = _unique_labels_for_dataset_summary_table(st.get("unique_posture_labels_ground"))
        uact[0] |= oa
        upos[0] |= op
        if b in (1, 2, 3, 4, 5):
            uact[b] |= oa
            upos[b] |= op
    return uact, upos


def _figure_aligned_ground_labels_table(
    *,
    plot_title: str,
    sorted_labels: List[str],
    per_setup_sets: Dict[int, set],
    k_order: Tuple[int, ...] = (1, 2, 3, 4, 5, 0),
) -> go.Figure:
    """
    One row per label (global sorted order). Setup columns repeat the label if that
    setup contains it, else empty string, so the same class name lines up horizontally.
    """
    header_vals = [
        "#",
        "Label",
        "Setup 1",
        "S2 auto",
        "S2 manual",
        "S2 IAA",
        "Setup 3",
        "Overall",
    ]
    n = len(sorted_labels)
    row_idx = [str(i + 1) for i in range(n)]
    col_values: List[List[str]] = [row_idx, list(sorted_labels)]
    for k in k_order:
        sk = per_setup_sets[k]
        col_values.append([lab if lab in sk else "" for lab in sorted_labels])

    stripe_a, stripe_b = "lavender", "white"
    row_colors = [stripe_a if i % 2 == 0 else stripe_b for i in range(n)]
    fill_color = [row_colors for _ in range(8)]

    fig = go.Figure(
        data=[
            go.Table(
                columnwidth=[0.06, 0.22] + [0.12] * 6,
                header=dict(
                    values=header_vals,
                    fill_color="rgb(175, 238, 238)",
                    align=["center", "left"] + ["left"] * 6,
                    font=dict(size=13, color="black"),
                    height=36,
                ),
                cells=dict(
                    values=col_values,
                    align=["center", "left"] + ["left"] * 6,
                    font=dict(size=12),
                    height=26,
                    fill_color=fill_color,
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=plot_title, x=0.01, xanchor="left"),
        margin=dict(l=20, r=20, t=72, b=20),
    )
    return fig


def save_plotly_unique_ground_classes_table_html(
    statistics_per_video: dict,
    output_path: str,
) -> None:
    """
    Two Plotly tables (actions, postures): one row per label in **Overall** sorted order;
    each setup column shows that label only if present there, else blank — horizontal alignment.
    Same label merges / exclusions as ``build_latex_dataset_summary`` (see module constants).
    """
    uact, upos = aggregate_ground_class_sets_by_setup(statistics_per_video)
    labels_act = sorted(str(x) for x in uact[0])
    labels_pos = sorted(str(x) for x in upos[0])

    fig_act = _figure_aligned_ground_labels_table(
        plot_title=(
            "actions_ground — merged labels (Aggression->Neg_Interact, ...), "
            "excluding Video_Problem & Other; cell = label if setup has it"
        ),
        sorted_labels=labels_act,
        per_setup_sets=uact,
    )
    fig_pos = _figure_aligned_ground_labels_table(
        plot_title=(
            "postures_ground — same merge/exclude rules as actions; "
            "cell = label if setup has it"
        ),
        sorted_labels=labels_pos,
        per_setup_sets=upos,
    )

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    html_a = fig_act.to_html(include_plotlyjs="cdn", full_html=False)
    html_b = fig_pos.to_html(include_plotlyjs=False, full_html=False)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
            "<title>Unique ground labels by setup</title></head><body>\n"
        )
        f.write(html_a)
        f.write('<div style="height:32px"></div>\n')
        f.write(html_b)
        f.write("\n</body></html>\n")


def _latex_int(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def _latex_float(x: float, ndigits: int = 2) -> str:
    return f"{x:.{ndigits}f}"


def _console_int(n: int) -> str:
    return f"{int(n):,}"


def aggregate_dataset_summary(statistics_per_video: dict, fps: float = 25.0) -> dict:
    """
    Per-column metrics for the dataset summary (Setup 1, S2 auto/manual/IAA, Setup 3, Overall).
    ``bbox_rows`` = CSV row count (one row per track x frame bounding box).
    """
    buckets = {
        "setup_1": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
        "s2_auto": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
        "s2_manual": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
        "s2_iaa": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
        "setup_3": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
        "overall": {"videos": 0, "frames": 0, "tracks": 0, "bbox_rows": 0, "frames_per_track": 0.0},
    }
    uact = {k: set() for k in ("setup_1", "s2_auto", "s2_manual", "s2_iaa", "setup_3", "overall")}
    upos = {k: set() for k in uact}

    def _add(bucket: str, st: dict, o_act: set, o_pos: set) -> None:
        b = buckets[bucket]
        nt = float(len((st.get("frames_per_track") or {})))
        fpt = float(sum((st.get("frames_per_track") or {}).values()))
        b["videos"] += 1
        b["tracks"] += nt
        b["frames"] += float(int(st.get("total_frames", 0)))
        b["bbox_rows"] += float(int(st.get("number_of_df_rows", 0) or 0))
        b["frames_per_track"] += fpt
        uact[bucket] |= o_act
        upos[bucket] |= o_pos

    for st in statistics_per_video.values():
        su = str(st.get("setup_id", "")).strip()
        w = normalized_way_of_tracking_int_from_raw(st.get("way_of_tracking", 0))
        vidn = _video_id_numeric_from_stats(st)
        o_act = _unique_labels_for_dataset_summary_table(st.get("unique_action_labels_ground"))
        o_pos = _unique_labels_for_dataset_summary_table(st.get("unique_posture_labels_ground"))
        _add("overall", st, o_act, o_pos)
        if su == "1":
            _add("setup_1", st, o_act, o_pos)
        elif su == "3":
            _add("setup_3", st, o_act, o_pos)
        elif su == "2":
            if w == 1 and HOLDOUT_VIDEO_ID_MIN <= vidn <= HOLDOUT_VIDEO_ID_MAX:
                _add("s2_iaa", st, o_act, o_pos)
            elif w == 0:
                _add("s2_auto", st, o_act, o_pos)
            elif w == 1:
                _add("s2_manual", st, o_act, o_pos)
            else:
                _add("s2_auto", st, o_act, o_pos)

    def avg_track_s(bucket: str) -> float:
        b = buckets[bucket]
        if b["tracks"] <= 0:
            return 0.0
        return b["frames_per_track"] / b["tracks"] / fps

    return {
        "buckets": buckets,
        "avg_track_s": {k: avg_track_s(k) for k in buckets},
        "unique_action_classes": {k: len(uact[k]) for k in uact},
        "unique_posture_classes": {k: len(upos[k]) for k in upos},
        "fps": fps,
    }


def format_console_dataset_summary(
    statistics_per_video: dict,
    majority_action_stats: Optional[dict] = None,
    fps: float = 25.0,
) -> str:
    """Human-readable dataset summary for the ``overall_stats`` CLI."""
    agg = aggregate_dataset_summary(statistics_per_video, fps=fps)
    b = agg["buckets"]
    avg = agg["avg_track_s"]
    uact = agg["unique_action_classes"]
    upos = agg["unique_posture_classes"]

    cols = [
        ("Setup 1", "setup_1"),
        ("S2 auto", "s2_auto"),
        ("S2 manual", "s2_manual"),
        ("S2 IAA", "s2_iaa"),
        ("Setup 3", "setup_3"),
        ("Overall", "overall"),
    ]

    def row(label: str, values, width: int = 14, fmt=None) -> str:
        if fmt is None:
            cells = [f"{v:>{width}}" for v in values]
        else:
            cells = [f"{fmt(v):>{width}}" for v in values]
        return f"  {label:<28}" + "".join(cells)

    header_vals = [name for name, _ in cols]
    lines = [
        "BIG BROILER — dataset summary",
        "",
        "Terminology",
        "  • Bounding-box row: one CSV row = one chicken track at one video frame.",
        "  • Duplicate rows: the same (video, track, frame) key appears in more than one CSV row.",
        "",
    ]

    if majority_action_stats:
        tr = majority_action_stats.get("n_total_rows", 0)
        n_uq = majority_action_stats.get("n_globally_unique_bbox_rows", 0)
        n_dup = majority_action_stats.get("n_duplicate_rows", 0)
        mr = majority_action_stats.get("n_majority_rows", 0)
        pu = majority_action_stats.get("sum_unique_frames_annot", 0)
        um = majority_action_stats.get("sum_unique_frames_with_any_maj", 0)
        if tr:
            lines.extend(
                [
                    "Annotation rows (from CSV files)",
                    f"  Bounding-box rows ........................ {_console_int(tr)}",
                ]
            )
            if n_uq:
                dup_note = f" ({_console_int(n_dup)} duplicate rows)" if n_dup else ""
                lines.append(
                    f"  Unique (video, track, frame) keys ........ {_console_int(n_uq)}{dup_note}"
                )
            lines.extend(
                [
                    f"  Labelled frames .......................... {_console_int(int(b['overall']['frames']))}",
                    f"  Tracks ................................. {_console_int(int(b['overall']['tracks']))}",
                    f"  Videos ................................. {_console_int(int(b['overall']['videos']))}",
                    "",
                    "Majority-class actions (actions_ground only, 14 classes)",
                    f"  Rows with majority class ............... {_console_int(mr)} / {_console_int(tr)}"
                    f" ({100.0 * mr / tr:.1f}%)",
                ]
            )
            if pu:
                lines.append(
                    f"  Frames with >=1 majority-class track ... {_console_int(um)} / {_console_int(pu)}"
                    f" ({100.0 * um / pu:.1f}%)"
                )
            lines.append("")

    lines.extend(
        [
            "By setup (Setup 2: auto SORT | manual CV | IAA holdout clips)",
            row("", header_vals, width=14),
            row(
                "Videos",
                [int(b[key]["videos"]) for _, key in cols],
                fmt=_console_int,
            ),
            row(
                "Labelled frames",
                [int(b[key]["frames"]) for _, key in cols],
                fmt=_console_int,
            ),
            row(
                "Tracks",
                [int(b[key]["tracks"]) for _, key in cols],
                fmt=_console_int,
            ),
            row(
                "Avg. track [s]",
                [avg[key] for _, key in cols],
                fmt=lambda x: f"{x:.2f}",
            ),
            row(
                "Bounding-box rows",
                [int(b[key]["bbox_rows"]) for _, key in cols],
                fmt=_console_int,
            ),
            row(
                "Action classes (postures)",
                [f"{uact[key]} ({upos[key]})" for _, key in cols],
                width=14,
            ),
            "",
            f"Setup 2 IAA: video_id in [{HOLDOUT_VIDEO_ID_MIN}, {HOLDOUT_VIDEO_ID_MAX}], manual tracking.",
            f"Avg. track [s] = (sum of frames per track) / (track count) / {int(fps)} fps.",
        ]
    )
    return "\n".join(lines)


def build_latex_dataset_summary(statistics_per_video: dict, fps: float = 25.0) -> str:
    """
    LaTeX table: Setup1 | S2a | S2b | S2c (IAA) | S3 | Overall.

    Setup~2: ``setup_id`` from filename token 1; way_of_tracking = token 5
    (0 = automated SORT, 1 = full manual). IAA column = Setup~2, way=1, and
    video_id in [HOLDOUT_VIDEO_ID_MIN, HOLDOUT_VIDEO_ID_MAX]. Remaining way=0
    Setup~2 videos = automated curation; other way=1 = manual CV.
    """
    agg = aggregate_dataset_summary(statistics_per_video, fps=fps)
    b = agg["buckets"]
    avg = agg["avg_track_s"]
    uact = agg["unique_action_classes"]
    upos = agg["unique_posture_classes"]

    s1 = int(b["setup_1"]["videos"])
    s2a_v = int(b["s2_auto"]["videos"])
    s2b_v = int(b["s2_manual"]["videos"])
    s2c_v = int(b["s2_iaa"]["videos"])
    s3 = int(b["setup_3"]["videos"])
    o_v = int(b["overall"]["videos"])

    w_parts = [
        (r"$\times$", r"$\times$", r"$\checkmark$", r"$\checkmark$", r"$\times$", r"\textemdash"),
        (r"1", r"1", r"1", r"3", r"1", r"\textemdash"),
        (
            _latex_int(s1),
            _latex_int(s2a_v),
            _latex_int(s2b_v),
            _latex_int(s2c_v),
            _latex_int(s3),
            _latex_int(o_v),
        ),
        (
            _latex_int(int(b["setup_1"]["frames"])),
            _latex_int(int(b["s2_auto"]["frames"])),
            _latex_int(int(b["s2_manual"]["frames"])),
            _latex_int(int(b["s2_iaa"]["frames"])),
            _latex_int(int(b["setup_3"]["frames"])),
            _latex_int(int(b["overall"]["frames"])),
        ),
        (
            _latex_int(int(b["setup_1"]["tracks"])),
            _latex_int(int(b["s2_auto"]["tracks"])),
            _latex_int(int(b["s2_manual"]["tracks"])),
            _latex_int(int(b["s2_iaa"]["tracks"])),
            _latex_int(int(b["setup_3"]["tracks"])),
            _latex_int(int(b["overall"]["tracks"])),
        ),
        (
            _latex_float(avg["setup_1"]),
            _latex_float(avg["s2_auto"]),
            _latex_float(avg["s2_manual"]),
            _latex_float(avg["s2_iaa"]),
            _latex_float(avg["setup_3"]),
            _latex_float(avg["overall"]),
        ),
        (
            _latex_int(int(b["setup_1"]["bbox_rows"])),
            _latex_int(int(b["s2_auto"]["bbox_rows"])),
            _latex_int(int(b["s2_manual"]["bbox_rows"])),
            _latex_int(int(b["s2_iaa"]["bbox_rows"])),
            _latex_int(int(b["setup_3"]["bbox_rows"])),
            _latex_int(int(b["overall"]["bbox_rows"])),
        ),
        (
            f"{_latex_int(uact['setup_1'])} ({_latex_int(upos['setup_1'])})",
            f"{_latex_int(uact['s2_auto'])} ({_latex_int(upos['s2_auto'])})",
            f"{_latex_int(uact['s2_manual'])} ({_latex_int(upos['s2_manual'])})",
            f"{_latex_int(uact['s2_iaa'])} ({_latex_int(upos['s2_iaa'])})",
            f"{_latex_int(uact['setup_3'])} ({_latex_int(upos['setup_3'])})",
            f"{_latex_int(uact['overall'])} ({_latex_int(upos['overall'])})",
        ),
    ]
    cap2 = (
        f"Setup~2: (2) automated SORT, way=0; (3) manual way=1 outside the IAA "
        f"range; (4) IAA, way=1 and video\\_id $\\in$ "
        f"[{HOLDOUT_VIDEO_ID_MIN},{HOLDOUT_VIDEO_ID_MAX}]. "
        f"BB = row counts; classes: unique "
        f"\\texttt{{actions\\_ground}} (unique \\texttt{{postures\\_ground}}); "
        f"class counts merge "
        f"\\texttt{{Aggression}}$\\to$\\texttt{{Neg\\_Interact}}, "
        f"\\texttt{{Body\\_Shaking}}$\\to$\\texttt{{Shaking}}, "
        f"\\texttt{{Resting}}$\\to$\\texttt{{Inactive}}, "
        f"\\texttt{{Running}}$\\to$\\texttt{{Locomotion}}, "
        f"and exclude \\texttt{{Video\\_Problem}}, \\texttt{{Other}}. "
        f"Avg.\\ track [s] = (frames per track sum)/(track count)/{int(fps)}. "
    )
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        rf"\caption{{Dataset summary. {cap2}}}",
        r"\label{tab:dataset_summary}",
        r"\begin{adjustbox}{center}",
        r"\begin{tabular}{@{}l r | r r r | r r@{}}",
        r"\toprule",
        r"    & \textbf{Setup 1} & \multicolumn{3}{c|}{\textbf{Setup 2}} & \textbf{Setup 3} & \textbf{Overall} \\",
        r"\midrule",
        r"\textbf{Manually annotated tracks?} & " + " & ".join(w_parts[0]) + r" \\",
        r"\textbf{Concurrent action annotations} & " + " & ".join(w_parts[1]) + r" \\",
        r"\midrule",
        r"\textbf{Videos} & " + " & ".join(w_parts[2]) + r" \\",
        r"\textbf{Labelled frames} & " + " & ".join(w_parts[3]) + r" \\",
        r"\textbf{Tracks} & " + " & ".join(w_parts[4]) + r" \\",
        r"\textbf{Avg. track duration [s]} & " + " & ".join(w_parts[5]) + r" \\",
        r"\textbf{Bounding-box rows} & " + " & ".join(w_parts[6]) + r" \\",
        r"\textbf{Unique classes: actions (postures)} & " + " & ".join(w_parts[7]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table*}",
    ]
    note = (
        f"% S2: auto~{int(s2a_v)}v,~manual~{int(s2b_v)}v,~IAA~{int(s2c_v)}v. "
        f"IAA~video\\_id~{HOLDOUT_VIDEO_ID_MIN}--{HOLDOUT_VIDEO_ID_MAX}."
    )
    return "\n".join([note, "", "\n".join(lines), ""])


def generate_statistics(annotations_path):
    """
    Statistics for CSVs with columns:
    frame, track, x1, y1, x2, y2,
    actions_annotator_*, postures_annotator_* (optional, any index),
    actions_ground, postures_ground.
    One DataFrame row = one bounding box. ``total_frames`` = unique frame indices;
    ``number_of_df_rows`` = bounding box (row) count. ``activity_instances`` uses
    *ground* columns for downstream plots.
    """
    print("Generating statistics...")
    statistics_per_video = {}
    required = ("frame", "track", "actions_ground", "postures_ground")
    ground_cols = ("actions_ground", "postures_ground")

    for file in tqdm(sorted(os.listdir(annotations_path))):
        if not str(file).lower().endswith(".csv"):
            continue
        path = os.path.join(annotations_path, file)
        stem = filename_utils.stem_from_path(file)
        info = filename_utils.parse_stem(stem)
        video_id = str(info["video_id"])
        video_id_int = info["video_id"]
        setup_id = str(info["setup_id"])
        age = info["age"]
        width = info["width"]
        way_int = normalized_way_of_tracking_int_from_raw(info["way_of_tracking"])

        df = pd.read_csv(path, low_memory=False)
        for col in required:
            if col not in df.columns:
                raise ValueError(
                    f"Missing {col!r} in {path!r} (expected at least: {list(required)})."
                )
        a_ann, p_ann = discover_annotator_label_columns(df)
        all_label_cols = [c for c in list(ground_cols) + a_ann + p_ann if c in df.columns]
        if not all_label_cols:
            raise ValueError(f"No action/posture label columns in {path!r}")

        unique_tracks = df["track"].unique()
        frames_per_track = {}
        activity_instances: Dict[str, List] = {}
        raw_vals = (
            pd.concat([df[c] for c in all_label_cols], ignore_index=True)
            if all_label_cols
            else pd.Series([], dtype=object)
        )
        unique_vals = raw_vals.unique() if len(raw_vals) else []
        non_string_global = sum(
            1
            for a in unique_vals
            if a is not None
            and not (isinstance(a, float) and pd.isna(a))
            and not isinstance(a, str)
        )
        number_of_non_string_activities = int(non_string_global * len(unique_tracks))
        labels_sorted = sorted(
            {x for x in (_norm_ground_label(v) for v in unique_vals) if x is not None}
        )
        u_act = {x for x in df[ground_cols[0]].map(_norm_ground_label) if x is not None}
        u_pos = {x for x in df[ground_cols[1]].map(_norm_ground_label) if x is not None}

        for track in unique_tracks:
            track_rows = df[df["track"] == track]
            frames_per_track[track] = int(track_rows["frame"].nunique())
            for label in labels_sorted:
                for col in ground_cols:
                    mask = track_rows[col].map(_norm_ground_label) == label
                    frames = track_rows.loc[mask, "frame"].sort_values().values
                    instances = _run_lengths_sorted_frames(frames)
                    if not instances:
                        continue
                    if label not in activity_instances:
                        activity_instances[label] = list(instances)
                    else:
                        activity_instances[label] += instances

        total_frames = int(df["frame"].nunique())
        n_rows = int(len(df))
        if all(c in df.columns for c in ("x1", "x2")):
            dfc = df.copy()
            dfc["bb_width"] = (dfc["x2"] * width - dfc["x1"] * width)
            mbb = float(dfc["bb_width"].mean())
        else:
            mbb = 0.0

        new_stats = {
            "video_id": video_id,
            "video_id_int": video_id_int,
            "filename_stem": stem,
            "mean_bb_width": mbb,
            "frames_per_track": frames_per_track,
            "total_frames": total_frames,
            "age": age,
            "setup_id": setup_id,
            "way_of_tracking": way_int,
            "activity_instances": activity_instances,
            "number_of_df_rows": n_rows,
            "annotator_action_columns": a_ann,
            "annotator_posture_columns": p_ann,
            "unique_action_labels_ground": sorted(u_act),
            "unique_posture_labels_ground": sorted(u_pos),
            "number_of_non_string_activities": number_of_non_string_activities,
            "total_bb_instances_video": compute_total_bb_instances_video(
                activity_instances, n_rows
            ),
        }
        statistics_per_video[video_id] = new_stats
    return statistics_per_video
