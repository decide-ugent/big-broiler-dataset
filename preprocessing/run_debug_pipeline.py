"""Run preprocessing steps 1–10 on a single clip for smoke-testing.

Each step script already supports ``--debug`` / ``--video-stem``; this wrapper
chains them in order so you can verify the full pipeline without processing all
102 videos.

Steps 1–5 and 9 run fully for one clip. Steps 6, 8, and 10 accept the same
flags but only emit partial split/aggregate output (they still read the bundled
``TAS_*_track_ids_v1.json`` for routing). Step 7 is skipped by default because
it balances splits across the whole dataset; use ``--include-step-7`` to run it
anyway (writes non-``_v1`` JSON in the current working directory).

Examples::

    python preprocessing/run_debug_pipeline.py --debug
    python preprocessing/run_debug_pipeline.py --video-stem 051_2_29_1920_014_1_05
    python preprocessing/run_debug_pipeline.py --debug --from-step 3 --to-step 5
    python preprocessing/run_debug_pipeline.py --debug --isolated-output
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

import config  # noqa: E402
from preprocessing._debug import add_debug_args, selected_stem  # noqa: E402

PYTHON = sys.executable
TAD_MIN_TRACK_LENGTHS = (32, 64, 128)


def _stem_flag(args) -> list[str]:
    stem = selected_stem(args)
    if stem:
        return ["--video-stem", stem]
    return ["--debug"]


def _processed_root(args) -> str:
    if args.isolated_output:
        stem = selected_stem(args) or config.DEBUG_VIDEO_STEM
        return os.path.join(config.PROCESSED_ROOT, f"_debug_{stem}")
    return args.processed_root


def _tas_dataset(processed_root: str) -> str:
    return os.path.join(processed_root, os.path.basename(config.TAS_DATASET_DIR))


def _run_step(name: str, argv: list[str], *, dry_run: bool) -> None:
    script = os.path.join(HERE, name)
    cmd = [PYTHON, script, *argv]
    print(f"\n{'=' * 72}")
    print(" ".join(cmd))
    print("=" * 72)
    if dry_run:
        return
    t0 = time.monotonic()
    subprocess.run(cmd, check=True, cwd=HERE)
    print(f"Finished {name} in {time.monotonic() - t0:.1f}s")


def _step_commands(args, processed_root: str) -> list[tuple[int, str, list[str]]]:
    stem_argv = _stem_flag(args)
    tas = _tas_dataset(processed_root)
    activity_counts = os.path.join(processed_root, "debug_activity_counts.json")

    commands: list[tuple[int, str, list[str]]] = [
        (
            1,
            "step_1_extract_frames_from_videos.py",
            [
                "--frames", os.path.join(processed_root, "frames"),
                *stem_argv,
            ],
        ),
        (
            2,
            "step_2_extract_cropped_track_videos_from_frames.py",
            [
                "--frames", os.path.join(processed_root, "frames"),
                "--tas-dataset", tas,
                *stem_argv,
            ],
        ),
        (
            3,
            "step_3_extract_cropped_track_labels_from_annotations.py",
            [
                "--frames", os.path.join(processed_root, "frames"),
                "--tas-dataset", tas,
                "--require-frames",
                *stem_argv,
            ],
        ),
    ]

    for min_frames in TAD_MIN_TRACK_LENGTHS:
        commands.append(
            (
                4,
                "step_4_cut_into_per_activity_segments.py",
                [
                    "--minimum_track_length_frames", str(min_frames),
                    "--tas-dataset", tas,
                    "--output_path",
                    os.path.join(processed_root, f"TAD_DATASET_320_20P_{min_frames}F"),
                    *stem_argv,
                ],
            )
        )

    commands.append(
        (
            5,
            "step_5_split_TAD_clips_in_equal_segments.py",
            ["--processed-root", processed_root, *stem_argv],
        )
    )
    commands.append(
        (
            6,
            "step_6_gather_data_to_select_test_track_ids_from_TAS.py",
            ["--tas-dataset", tas, "--output", activity_counts, *stem_argv],
        ),
    )

    if args.include_step_7:
        commands.append(
            (
                7,
                "step_7_make_split_TAS_train_test_val.py",
                ["--activity-counts", activity_counts, *stem_argv],
            ),
        )

    commands.extend(
        [
            (
                8,
                "step_8_create_splits_for_TAD.py",
                ["--processed-root", processed_root, *stem_argv],
            ),
            (
                9,
                "step_9_cut_TAS_into_equal_sized_segments.py",
                [
                    "--tas-dataset", tas,
                    "--output", tas + "_CUT",
                    *stem_argv,
                ],
            ),
            (
                10,
                "step_10_do_TAS_split.py",
                [
                    "--dataset-root", tas + "_CUT",
                    "--dataset-output-root", tas + "_CUT_SPLIT",
                    *stem_argv,
                ],
            ),
        ]
    )
    return commands


def _parse_step_range(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 1, 10
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        return int(start_s), int(end_s)
    step = int(spec)
    return step, step


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run preprocessing steps 1–10 on a single clip (smoke test).",
    )
    add_debug_args(parser)
    parser.add_argument(
        "--processed-root",
        type=str,
        default=config.PROCESSED_ROOT,
        help="Where to write intermediate artifacts (default: config.PROCESSED_ROOT).",
    )
    parser.add_argument(
        "--isolated-output",
        action="store_true",
        help=f"Write under {{PROCESSED_ROOT}}/_debug_<stem> instead of --processed-root.",
    )
    parser.add_argument(
        "--from-step",
        type=int,
        default=None,
        metavar="N",
        help="First step to run (1–10, default 1).",
    )
    parser.add_argument(
        "--to-step",
        type=int,
        default=None,
        metavar="N",
        help="Last step to run (1–10, default 10).",
    )
    parser.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Shorthand range, e.g. '3-5' or '9' (overrides --from-step/--to-step).",
    )
    parser.add_argument(
        "--include-step-7",
        action="store_true",
        help="Run step 7 (optional split regeneration from partial activity counts).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    args = parser.parse_args()

    if not selected_stem(args):
        parser.error("Pick a clip with --debug or --video-stem STEM.")

    if args.steps:
        step_from, step_to = _parse_step_range(args.steps)
    else:
        step_from = args.from_step if args.from_step is not None else 1
        step_to = args.to_step if args.to_step is not None else 10

    processed_root = _processed_root(args)
    stem = selected_stem(args)
    print(f"Debug pipeline for clip: {stem}")
    print(f"Processed root: {processed_root}")
    print(f"Steps: {step_from}–{step_to}" + ("" if args.include_step_7 else " (step 7 skipped)"))

    all_commands = _step_commands(args, processed_root)
    for step_num, script, argv in all_commands:
        if step_num < step_from or step_num > step_to:
            continue
        _run_step(script, argv, dry_run=args.dry_run)

    if not args.dry_run:
        print("\nDebug pipeline finished.")


if __name__ == "__main__":
    main()
