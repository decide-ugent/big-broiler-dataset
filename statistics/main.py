"""Dataset statistics CLI.

Commands:
  stats          Build per-video statistics and render the activity / area figures.
  overall_stats  Aggregate the pickled statistics into a console summary table,
                 a LaTeX dataset-summary file, and a Plotly per-setup unique-class table.

All inputs read the ``actions_ground`` / ``postures_ground`` columns directly;
``*_annotator_*`` columns are ignored here. Run from the repo root, e.g.::

    python -m statistics.main stats
    python -m statistics.main overall_stats
"""

import argparse
import glob
import os
import pickle

import pandas as pd

import config
import filename_utils
from statistics.data_processing import (
    ACTIVITY_TRANSLATION_BB,
    build_latex_dataset_summary,
    enrich_statistics_with_bb_video_totals,
    format_console_dataset_summary,
    generate_statistics,
    save_plotly_unique_ground_classes_table_html,
    _norm_ground_label,
)
from statistics.visualisation import (
    generate_activity_area_plots,
    generate_per_activity_plots,
)


def _majority_class_action_stats_from_csvs(annotations_path, majority_classes, action_label_translation):
    """
    Count labels from actions_ground only (ignores postures_ground and other columns).
    Membership uses the same merges as ``ACTIVITY_TRANSLATION_BB``.
    """
    majority_set = set(majority_classes)
    n_majority_rows = 0
    n_total_rows = 0
    sum_unique_frames_annot = 0
    sum_unique_frames_with_any_maj = 0
    key_parts = []
    n_rows_in_files_without_actions = 0
    n_files_without_actions_ground = 0
    for path in sorted(glob.glob(os.path.join(annotations_path, "*.csv"))):
        df = pd.read_csv(path, low_memory=False)
        n_total_rows += len(df)
        stem = filename_utils.stem_from_path(path)
        try:
            video_id = filename_utils.parse_stem(stem)["video_id"]
        except (ValueError, IndexError):
            video_id = None
        if video_id is not None and "track" in df.columns and "frame" in df.columns:
            key_parts.append(
                df.assign(_video_id=str(video_id))[["_video_id", "track", "frame"]].drop_duplicates()
            )
        if "actions_ground" not in df.columns:
            n_files_without_actions_ground += 1
            n_rows_in_files_without_actions += len(df)
            continue
        sum_unique_frames_annot += int(df["frame"].nunique())
        ag = df["actions_ground"].map(_norm_ground_label)
        canonical = ag.map(lambda v: (None if v is None else action_label_translation.get(v, v)))
        mask = canonical.isin(majority_set)
        n_majority_rows += int(mask.sum())
        sum_unique_frames_with_any_maj += int(df.loc[mask, "frame"].nunique())
    if not key_parts:
        n_globally_unique_bbox_rows = n_total_rows
        n_duplicate_rows = 0
    else:
        n_globally_unique_bbox_rows = int(
            pd.concat(key_parts, ignore_index=True)
            .drop_duplicates(subset=["_video_id", "track", "frame"])
            .shape[0]
        )
        n_duplicate_rows = max(0, n_total_rows - n_globally_unique_bbox_rows)
    return {
        "n_majority_rows": n_majority_rows,
        "n_total_rows": n_total_rows,
        "n_globally_unique_bbox_rows": n_globally_unique_bbox_rows,
        "n_duplicate_rows": n_duplicate_rows,
        "n_files_without_actions_ground": n_files_without_actions_ground,
        "n_rows_in_files_without_actions_ground": n_rows_in_files_without_actions,
        "sum_unique_frames_annot": sum_unique_frames_annot,
        "sum_unique_frames_with_any_maj": sum_unique_frames_with_any_maj,
    }


def main():
    parser = argparse.ArgumentParser(description="Broiler Activity Analysis Tool")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    default_annotations = config.ANNOTATIONS_DIR
    default_output = config.OUTPUTS_DIR

    stats_parser = subparsers.add_parser("stats", help="Generate statistical figures")
    stats_parser.add_argument("--annotations", type=str, default=default_annotations,
                              help="Path to annotation directory")
    stats_parser.add_argument("--bins", type=int, default=5,
                              help="Number of bins for age categorization")
    stats_parser.add_argument("--output_folder", type=str, default=default_output,
                              help="Output folder")
    stats_parser.add_argument(
        "--activity_distribution_side_by_side",
        action="store_true",
        help="Place activity distribution subplots A|B side by side (default: A above B).",
    )

    overall_stats_parser = subparsers.add_parser("overall_stats", help="Generate overall statistics")
    overall_stats_parser.add_argument(
        "--stats_filename",
        type=str,
        default=os.path.join(default_output, "statistics_per_video.pkl"),
        help="Path to statistics pickle (built by the stats command)",
    )
    overall_stats_parser.add_argument(
        "--annotations",
        type=str,
        default=default_annotations,
        help="Directory of CSVs (actions_ground) for majority-class action-only frame counts.",
    )
    overall_stats_parser.add_argument(
        "--unique_classes_html",
        type=str,
        default=os.path.join(default_output, "unique_ground_classes_by_setup.html"),
        help="Path for Plotly HTML table of unique actions_ground / postures_ground per setup.",
    )
    overall_stats_parser.add_argument(
        "--latex_output",
        type=str,
        default=os.path.join(default_output, "dataset_summary_table.tex"),
        help="Path for the LaTeX dataset-summary table.",
    )

    args = parser.parse_args()

    if args.command == "stats":
        os.makedirs(args.output_folder, exist_ok=True)

        # Pickle is reused if present; delete it to rebuild from CSVs.
        stats_filename = os.path.join(args.output_folder, "statistics_per_video.pkl")
        if not os.path.exists(stats_filename):
            statistics_per_video = generate_statistics(args.annotations)
            with open(stats_filename, "wb") as f:
                pickle.dump(statistics_per_video, f)
        else:
            with open(stats_filename, "rb") as f:
                statistics_per_video = pickle.load(f)

        n_bb, n_way = enrich_statistics_with_bb_video_totals(statistics_per_video)
        if n_bb or n_way:
            with open(stats_filename, "wb") as f:
                pickle.dump(statistics_per_video, f)

        generate_activity_area_plots(statistics_per_video, args.bins, args.output_folder)
        generate_per_activity_plots(
            statistics_per_video,
            args.output_folder,
            stack_subplots_vertically=not args.activity_distribution_side_by_side,
        )
        print("Statistics generation complete.")
    elif args.command == "overall_stats":
        with open(args.stats_filename, "rb") as f:
            statistics_per_video = pickle.load(f)

        n_bb, n_way = enrich_statistics_with_bb_video_totals(statistics_per_video)
        if n_bb or n_way:
            with open(args.stats_filename, "wb") as f:
                pickle.dump(statistics_per_video, f)

        majority_classes = [
            "Inactive", "Eat", "Explor_Forag", "Locomotion", "Out_Of_Sight",
            "Preening", "Sleeping", "Drink", "Panting", "Stretching",
            "Short_Leg_Move", "Feather_Pecking", "Scratching", "Dust_Bathing",
        ]

        m_action = _majority_class_action_stats_from_csvs(
            args.annotations, majority_classes, ACTIVITY_TRANSLATION_BB
        )

        print(format_console_dataset_summary(statistics_per_video, m_action))

        latex_table = build_latex_dataset_summary(statistics_per_video)
        latex_dir = os.path.dirname(os.path.abspath(args.latex_output))
        if latex_dir:
            os.makedirs(latex_dir, exist_ok=True)
        with open(args.latex_output, "w", encoding="utf-8") as f:
            f.write(latex_table)

        save_plotly_unique_ground_classes_table_html(statistics_per_video, args.unique_classes_html)

        print("")
        print("Outputs")
        print(f"  LaTeX table .............. {args.latex_output}")
        print(f"  Class lists (Plotly) ..... {args.unique_classes_html}")
        print("")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
