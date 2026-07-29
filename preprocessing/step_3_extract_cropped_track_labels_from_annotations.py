"""Step 3 — write per-track-segment label CSVs aligned with the cropped clips.

Release CSVs have exactly one row per ``(frame, track)`` bounding box. For each
track, contiguous frame runs become segments; frame numbers are made relative to
the segment start. The downstream steps expect an ``activity`` column, so it is
set from ``actions_ground`` (an internal alias); ``postures_ground`` is kept too.

Output: ``{TAS_DATASET}/labels/{stem}/{track:04d}_{segment:03d}.csv``.
"""

import argparse
import glob
import os

import pandas as pd
from tqdm import tqdm

from _debug import add_debug_args, restrict, selected_stem

import config
import filename_utils


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract per-track-segment label CSVs from annotations.")
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument("--frames", type=str, default=config.FRAMES_DIR)
    parser.add_argument("--tas-dataset", type=str, default=config.TAS_DATASET_DIR)
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Only process clips whose extracted frame folder exists.",
    )
    add_debug_args(parser)
    args = parser.parse_args()

    os.makedirs(args.tas_dataset, exist_ok=True)

    all_annotation_files = sorted(glob.glob(os.path.join(args.annotations, "*.csv")))
    all_annotation_files = restrict(all_annotation_files, selected_stem(args))

    for annotation_file in all_annotation_files:
        print(f"Processing {annotation_file}")
        stem = filename_utils.stem_from_path(annotation_file)

        frames_path = os.path.join(args.frames, stem)
        if args.require_frames and not os.path.exists(frames_path):
            print(f"Skipping {stem} because its frame folder does not exist")
            continue

        df = pd.read_csv(annotation_file)
        # Internal alias so steps 4-10 (which read 'activity') keep working.
        df["activity"] = df["actions_ground"]

        tracks_labels_save_path = os.path.join(args.tas_dataset, "labels", stem)
        if os.path.exists(tracks_labels_save_path):
            print(f"Skipping {stem} because it already exists")
            continue
        os.makedirs(tracks_labels_save_path, exist_ok=True)

        frame_groups = df.groupby("frame")

        last_frame_numbers = {}
        segment_counters = {}
        current_segment_frames = {}
        segment_start_frames = {}

        for frame_number, frame_data in tqdm(frame_groups, desc=f"Processing labels for {stem}", total=len(frame_groups)):
            for track_id, track_frame_data in frame_data.groupby("track"):
                if track_id in last_frame_numbers:
                    frame_gap = frame_number - last_frame_numbers[track_id]
                    if frame_gap > 1:
                        if track_id in current_segment_frames and len(current_segment_frames[track_id]) > 0:
                            segment_df = pd.DataFrame(current_segment_frames[track_id])
                            segment_df.to_csv(
                                os.path.join(tracks_labels_save_path, f"{track_id:04d}_{segment_counters[track_id]:03d}.csv"),
                                index=False,
                            )
                        segment_counters[track_id] = segment_counters.get(track_id, 0) + 1
                        current_segment_frames[track_id] = []
                        segment_start_frames[track_id] = frame_number
                else:
                    segment_counters[track_id] = 1
                    current_segment_frames[track_id] = []
                    segment_start_frames[track_id] = frame_number

                if track_id not in current_segment_frames:
                    current_segment_frames[track_id] = []

                relative_frame = frame_number - segment_start_frames[track_id]

                # One row per (frame, track) in release CSVs.
                row = track_frame_data.iloc[0].to_dict()
                row["frame"] = relative_frame
                current_segment_frames[track_id].append(row)

                last_frame_numbers[track_id] = frame_number

        for track_id, frames in current_segment_frames.items():
            if len(frames) > 0:
                segment_df = pd.DataFrame(frames)
                segment_df.to_csv(
                    os.path.join(tracks_labels_save_path, f"{track_id:04d}_{segment_counters[track_id]:03d}.csv"),
                    index=False,
                )
