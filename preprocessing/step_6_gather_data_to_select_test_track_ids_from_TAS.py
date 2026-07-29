"""Step 6 — collect per-track activity-frame counts used to balance the splits.

Walks the TAS labels, skips Setup 1 clips younger than 23 days, and writes a JSON
mapping each track id to its ``activity`` frame counts.
"""

import argparse
import json
import os

import pandas as pd
from tqdm import tqdm

from _debug import add_debug_args, restrict, selected_stem

import config
import filename_utils


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gather per-track activity counts from TAS labels.")
    parser.add_argument("--tas-dataset", type=str, default=config.TAS_DATASET_DIR)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(config.PROCESSED_ROOT, "TAS_DATASET_320_20P_activity_counts.json"),
        help="Activity-counts JSON (default: under PROCESSED_ROOT, outside the repo).",
    )
    add_debug_args(parser)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    root = os.path.join(args.tas_dataset, "labels")
    list_of_dicts = {}

    video_folders = restrict(sorted(os.listdir(root)), selected_stem(args))
    for original_video_folder in tqdm(video_folders):
        info = filename_utils.parse_stem(original_video_folder)
        setup_id = info["setup_id"]
        age = info["age"]

        if setup_id == 1 and age <= 22:
            print(f"Skipping {original_video_folder} because setup {setup_id} and age {age} is not in the desired range")
            continue

        for broiler_video in os.listdir(os.path.join(root, original_video_folder)):
            track_id = broiler_video.split("_")[0]

            df = pd.read_csv(os.path.join(root, original_video_folder, broiler_video))

            activity_counts = {}
            for activity in df["activity"].unique():
                activity_counts[activity] = str((df["activity"] == activity).sum())
            list_of_dicts[track_id] = activity_counts

    with open(args.output, "w") as f:
        json.dump(list_of_dicts, f)
