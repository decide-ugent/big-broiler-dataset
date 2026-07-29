import os
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Medium slate gray: readable on both light and dark page backgrounds when
# PNGs keep a transparent (alpha) paper/plot background.
_DUAL_MODE_FG = "#737373"
_DUAL_MODE_GRID = "rgba(115, 115, 115, 0.35)"
_DUAL_MODE_AXIS_LINE = dict(
    showline=True,
    linewidth=1.2,
    linecolor=_DUAL_MODE_FG,
    mirror=True,
    tickcolor=_DUAL_MODE_FG,
)


def generate_activity_area_plots(statistics, num_bins=4, output_folder="outputs"):
    """Activity-annotation totals and mean bounding-box width, binned by broiler age."""
    name_translation_dict = {
        "1": "Setup 1",
        "2": "Setup 2",
        "3": "Setup 3",
    }
    data_for_viz = []

    ages = [int(stats["age"]) for stats in statistics.values()]
    min_age = min(ages) if ages else 0
    max_age = max(ages) if ages else 40

    bin_width = max(1, (max_age - min_age + 1) // num_bins)
    age_bins = []

    for i in range(num_bins):
        bin_start = min_age + i * bin_width
        bin_end = min_age + (i + 1) * bin_width - 1 if i < num_bins - 1 else max_age
        age_bins.append((bin_start, bin_end, f"{bin_start}-{bin_end}"))

    for video_id, stats in statistics.items():
        age = int(stats["age"])
        age_bin_label = None

        for bin_start, bin_end, bin_label in age_bins:
            if bin_start <= age <= bin_end:
                age_bin_label = bin_label
                break

        if age_bin_label is None:
            age_bin_label = f"{min_age}-{max_age}"

        setup_id = stats["setup_id"]
        setup_name = name_translation_dict.get(setup_id, f"Setup {setup_id}")

        total_activity_frames = 0
        for activity, instances in stats["activity_instances"].items():
            total_activity_frames += sum(instances)

        data_for_viz.append(
            {
                "video_id": video_id,
                "age": age,
                "age_bin": age_bin_label,
                "age_bin_label": age_bin_label,
                "setup_id": setup_id,
                "setup": setup_name,
                "total_activity_frames": total_activity_frames,
                "total_frames": stats["total_frames"],
                "mean_bb_width": stats["mean_bb_width"],
            }
        )

    df = pd.DataFrame(data_for_viz)

    color_dict = {
        "Setup 1": "rgb(1, 50, 32)",
        "Setup 2": "rgb(34, 139, 34)",
        "Setup 3": "rgb(144, 238, 144)",
    }

    to_plot_left = "total_activity_frames"
    to_plot_right = "mean_bb_width"
    activity_df = df.groupby(["setup", "age_bin_label"])[to_plot_left].sum().reset_index()
    area_df = df.groupby(["setup", "age_bin_label"])[to_plot_right].mean().reset_index()

    ordered_bins = [bin_label for _, _, bin_label in age_bins]

    df["age_bin_label"] = pd.Categorical(df["age_bin_label"], categories=ordered_bins, ordered=True)
    activity_df["age_bin_label"] = pd.Categorical(activity_df["age_bin_label"], categories=ordered_bins, ordered=True)
    area_df["age_bin_label"] = pd.Categorical(area_df["age_bin_label"], categories=ordered_bins, ordered=True)

    activity_df = activity_df.sort_values("age_bin_label")
    area_df = area_df.sort_values("age_bin_label")

    activity_pivot = activity_df.pivot(index="age_bin_label", columns="setup", values=to_plot_left).reset_index()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("A: Total Activity <br> Annotations", "B: Mean Bounding Box <br> Width (pixels)"),
        horizontal_spacing=0.1,
    )

    accumulated = [0] * len(activity_pivot)
    for exp in color_dict.keys():
        if exp in activity_pivot.columns:
            y_vals = activity_pivot[exp].values
            fig.add_trace(
                go.Bar(
                    x=activity_pivot["age_bin_label"],
                    y=y_vals,
                    base=accumulated,
                    name=exp,
                    offsetgroup=0,
                    marker_color=color_dict[exp],
                    showlegend=True,
                ),
                row=1,
                col=1,
            )
            accumulated = [old + new for old, new in zip(accumulated, y_vals)]

    offset = 0
    all_age_bins = ordered_bins

    for exp in color_dict.keys():
        exp_data = area_df[area_df["setup"] == exp].copy()
        if not exp_data.empty:
            exp_data = exp_data.set_index("age_bin_label")
            exp_data = exp_data.reindex(all_age_bins).fillna(0).reset_index()

            fig.add_trace(
                go.Bar(
                    x=exp_data["age_bin_label"],
                    y=exp_data[to_plot_right],
                    name=exp,
                    offsetgroup=offset,
                    marker_color=color_dict.get(exp, f"rgb({offset*50}, {offset*50}, {offset*50})"),
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
        offset += 1

    fig.update_layout(
        height=350,
        width=650,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.3,
            x=0.5,
            xanchor="center",
            font=dict(size=20, color=_DUAL_MODE_FG),
            itemsizing="constant",
            itemwidth=50,
        ),
        margin=dict(l=0, r=6, t=80, b=90),
        font=dict(family="Arial, sans-serif", size=24, color=_DUAL_MODE_FG),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    for annotation in fig.layout.annotations:
        annotation.update(font=dict(size=20, family="Arial, sans-serif", color=_DUAL_MODE_FG))

    fig.update_xaxes(title_font=dict(size=20, family="Arial, sans-serif", color=_DUAL_MODE_FG))
    fig.update_yaxes(
        title_font=dict(size=20, family="Arial, sans-serif", color=_DUAL_MODE_FG),
        title_standoff=0,
    )
    fig.update_xaxes(tickfont=dict(size=18, family="Arial, sans-serif", color=_DUAL_MODE_FG))
    fig.update_yaxes(tickfont=dict(size=18, family="Arial, sans-serif", color=_DUAL_MODE_FG))
    fig.update_yaxes(rangemode="tozero", row=1, col=1)

    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor=_DUAL_MODE_GRID,
        **_DUAL_MODE_AXIS_LINE,
    )
    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor=_DUAL_MODE_GRID,
        **_DUAL_MODE_AXIS_LINE,
    )

    fig.update_xaxes(title_text="Age Range (days)", row=1, col=1)
    fig.update_xaxes(title_text="Age Range (days)", row=1, col=2)

    os.makedirs(output_folder, exist_ok=True)
    fig_path_png = os.path.join(output_folder, "activity_and_area_statistics.png")
    fig.write_image(fig_path_png)

    fig_path_pdf = os.path.join(output_folder, "activity_and_area_statistics.pdf")
    fig.write_image(fig_path_pdf)
    time.sleep(1)  # otherwise get loading box on bottom right of plot
    fig.write_image(fig_path_pdf)

    print(f"Saved figures to {fig_path_png} in PNG, PDF")


# Fixed log-scale ticks (seconds) for activity distribution panel A.
_ACTIVITY_DIST_TOTAL_LOG_TICKS = (10.0, 100.0, 300.0, 1000.0, 10000.0, 100000.0)
_ACTIVITY_DIST_TOTAL_LOG_TICKTEXT = ("10", "100", "300", "1,000", "10,000", "100,000")


def generate_per_activity_plots(
    statistics,
    output_folder="outputs",
    stack_subplots_vertically=True,
):
    """
    Bar charts for total duration (A) and average duration per bout (B).

    stack_subplots_vertically: True = A above B (two rows); False = A left, B right.
    """
    activity_data = []
    activity_durations = []

    for video_id, stats in statistics.items():
        age = int(stats["age"])
        frames_per_activity = {}
        for activity, instances in stats["activity_instances"].items():
            frames_per_activity[activity] = sum(instances)

        activity_instances = stats.get("activity_instances", {})
        setup_id = stats["setup_id"]

        for activity, frame_count in frames_per_activity.items():
            if not isinstance(activity, str):
                continue

            minutes_count = frame_count / 25 / 60

            activity_data.append(
                {
                    "video_id": video_id,
                    "age": age,
                    "activity": activity,
                    "frame_count": frame_count,
                    "minutes_count": minutes_count,
                    "setup_id": setup_id,
                }
            )

            if activity in activity_instances:
                for duration in activity_instances[activity]:
                    duration_seconds = duration / 25.0
                    activity_durations.append(
                        {
                            "activity": activity,
                            "duration_seconds": duration_seconds,
                            "video_id": video_id,
                        }
                    )

    df = pd.DataFrame(activity_data)
    durations_df = pd.DataFrame(activity_durations)

    if df.empty:
        print("No activity data found to plot.")
        return

    activities_to_remove = ["Video_Problem", "Other"]
    df = df[~df["activity"].isin(activities_to_remove)]
    if not durations_df.empty:
        durations_df = durations_df[~durations_df["activity"].isin(activities_to_remove)]

    activity_mapping = {
        "Resting": "Inactive",
        # "Head_Shaking": "Sneezing",
        "Body_Shaking": "Shaking",
        "Running": "Locomotion",
        "Aggression": "Neg_Interact",
    }

    df["activity"] = df["activity"].replace(activity_mapping)
    if not durations_df.empty:
        durations_df["activity"] = durations_df["activity"].replace(activity_mapping)

    agg_df = df.groupby("activity")["minutes_count"].sum().reset_index()
    agg_df["seconds_total"] = agg_df["minutes_count"] * 60.0
    agg_df = agg_df.sort_values("seconds_total", ascending=False)

    blue_color = "#0066cc"
    orange_color = "#ff8c38"
    color_map = {
        "Locomotion": blue_color,
        "Standing": blue_color,
        "Sitting": blue_color,
        "Lying": blue_color,
    }

    bar_colors = [color_map.get(activity, orange_color) for activity in agg_df["activity"]]

    avg_durations = None
    if not durations_df.empty:
        avg_durations = durations_df.groupby("activity")["duration_seconds"].mean().reset_index()
        activity_order = agg_df["activity"].tolist()
        avg_durations = avg_durations.set_index("activity").reindex(activity_order).reset_index()
        avg_durations.fillna(0, inplace=True)

    if stack_subplots_vertically:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            shared_yaxes=False,
            vertical_spacing=0.14,
            row_heights=[0.52, 0.48],
            subplot_titles=(
                "A: Total Duration of Activities",
                "B: Average Duration per Activity",
            ),
        )
        row_a, col_a = 1, 1
        row_b, col_b = 2, 1
        fig_height, fig_width = 1000, 1200
    else:
        fig = make_subplots(
            rows=1,
            cols=2,
            shared_yaxes=True,
            horizontal_spacing=0.1,
            column_widths=[0.5, 0.5],
            subplot_titles=(
                "A: Total Duration of Activities",
                "B: Average Duration per Activity",
            ),
        )
        row_a, col_a = 1, 1
        row_b, col_b = 1, 2
        fig_height, fig_width = 800, 1800

    y_seconds = agg_df["seconds_total"].astype(float)
    y_bar_heights = np.maximum(y_seconds.to_numpy(), 1e-12)

    fig.add_trace(
        go.Bar(
            x=agg_df["activity"],
            y=y_bar_heights,
            marker_color=bar_colors,
            showlegend=False,
        ),
        row=row_a,
        col=col_a,
    )

    if avg_durations is not None and not avg_durations.empty:
        duration_bar_colors = [
            color_map.get(activity, orange_color) for activity in avg_durations["activity"]
        ]
        fig.add_trace(
            go.Bar(
                x=avg_durations["activity"],
                y=avg_durations["duration_seconds"],
                marker_color=duration_bar_colors,
                showlegend=False,
            ),
            row=row_b,
            col=col_b,
        )

    fig.add_trace(
        go.Bar(x=[None], y=[None], name="Postural States", marker_color=blue_color),
        row=row_a,
        col=col_a,
    )
    fig.add_trace(
        go.Bar(x=[None], y=[None], name="Other Actions", marker_color=orange_color),
        row=row_a,
        col=col_a,
    )

    fig.update_layout(
        height=fig_height,
        width=fig_width,
        font=dict(family="Arial, sans-serif", size=22, color=_DUAL_MODE_FG),
        margin=dict(l=0, r=5, t=80, b=50),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.1,
            xanchor="center",
            x=0.5,
            font=dict(size=26, color=_DUAL_MODE_FG),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    _y_grid = dict(
        showgrid=True,
        gridwidth=1.5,
        gridcolor=_DUAL_MODE_GRID,
        griddash="solid",
        zeroline=False,
        ticks="outside",
        ticklen=10,
        tickwidth=1.5,
        title_font=dict(color=_DUAL_MODE_FG),
        tickfont=dict(color=_DUAL_MODE_FG),
        **_DUAL_MODE_AXIS_LINE,
    )
    fig.update_yaxes(
        title_text="Labeled Video <br> (seconds)",
        type="log",
        tickmode="array",
        tickvals=list(_ACTIVITY_DIST_TOTAL_LOG_TICKS),
        ticktext=list(_ACTIVITY_DIST_TOTAL_LOG_TICKTEXT),
        range=(0, 5),
        row=row_a,
        col=col_a,
        **_y_grid,
    )

    fig.update_yaxes(
        title_text="Average Duration <br> (seconds)",
        nticks=12,
        tickmode="auto",
        tickformat=",d",
        row=row_b,
        col=col_b,
        **_y_grid,
    )

    fig.update_xaxes(
        title_text="Activity",
        tickangle=45,
        tickfont=dict(size=20, color=_DUAL_MODE_FG),
        title_font=dict(color=_DUAL_MODE_FG),
        row=row_a,
        col=col_a,
    )
    fig.update_xaxes(
        title_text="Activity",
        tickangle=45,
        tickfont=dict(size=20, color=_DUAL_MODE_FG),
        title_font=dict(color=_DUAL_MODE_FG),
        row=row_b,
        col=col_b,
    )

    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor=_DUAL_MODE_GRID,
        **_DUAL_MODE_AXIS_LINE,
    )
    for annotation in fig.layout.annotations:
        annotation.update(font=dict(size=24, family="Arial, sans-serif", color=_DUAL_MODE_FG))

    os.makedirs(output_folder, exist_ok=True)
    fig_path_png = os.path.join(output_folder, "activity_distribution.png")
    fig_path_pdf = os.path.join(output_folder, "activity_distribution.pdf")

    fig.write_image(fig_path_png, scale=8)
    fig.write_image(fig_path_pdf)
    time.sleep(1)  # Prevent loading box
    fig.write_image(fig_path_pdf)

    print(f"Saved activity distribution plot to {fig_path_png} in PNG, PDF")
