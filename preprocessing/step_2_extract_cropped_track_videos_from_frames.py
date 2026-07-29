"""Step 2 — crop a square, padded clip per track segment from the extracted frames.

Writes ``{TAS_DATASET}/videos/{stem}/{track:04d}_{segment:03d}.mp4``.
"""

import argparse
import glob
import os
import time

import cv2
import pandas as pd
from tqdm import tqdm

from _debug import add_debug_args, restrict, selected_stem
from exporting_track_utils import get_crop

import config
import filename_utils


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract cropped per-track videos from frames.")
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument("--frames", type=str, default=config.FRAMES_DIR)
    parser.add_argument("--tas-dataset", type=str, default=config.TAS_DATASET_DIR)
    parser.add_argument("--box-size", type=int, default=320)
    parser.add_argument("--percent-offset", type=float, default=0.2)
    add_debug_args(parser)
    args = parser.parse_args()

    box_size = args.box_size
    percent_offset = args.percent_offset
    os.makedirs(args.tas_dataset, exist_ok=True)

    all_annotation_files = sorted(glob.glob(os.path.join(args.annotations, "*.csv")))
    all_annotation_files = restrict(all_annotation_files, selected_stem(args))

    durations = []
    num_videos = len(all_annotation_files)

    for idx, annotation_file in enumerate(all_annotation_files):
        start_time = time.time()
        stem = filename_utils.stem_from_path(annotation_file)

        frames_path = os.path.join(args.frames, stem)

        if os.path.exists(frames_path):
            df = pd.read_csv(annotation_file)

            tracks_videos_save_path = os.path.join(args.tas_dataset, "videos", stem)
            if os.path.exists(tracks_videos_save_path):
                print(f"Skipping {stem} because it already exists")
                continue
            os.makedirs(tracks_videos_save_path, exist_ok=True)

            frame_groups = df.groupby("frame")

            last_frame_numbers = {}
            segment_counters = {}
            current_writers = {}

            for frame_number, frame_data in tqdm(frame_groups, desc=f"Processing frames for {stem}", total=len(frame_groups)):
                frame_data = frame_data.drop_duplicates(subset=["frame", "track", "x1", "y1", "x2", "y2"])

                frame_path = os.path.join(frames_path, f"{frame_number:06d}.jpg")
                frame = cv2.imread(frame_path)
                if frame is None:
                    print(f"Skipping {frame_path} because it does not exist")
                    continue

                width, height = frame.shape[1], frame.shape[0]

                for _, row in frame_data.iterrows():
                    track_id = row["track"]

                    if track_id in last_frame_numbers:
                        frame_gap = frame_number - last_frame_numbers[track_id]
                        if frame_gap > 1:
                            if track_id in current_writers:
                                current_writers[track_id].release()
                            segment_counters[track_id] = segment_counters.get(track_id, 0) + 1
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            current_writers[track_id] = cv2.VideoWriter(
                                os.path.join(tracks_videos_save_path, f"{track_id:04d}_{segment_counters[track_id]:03d}.mp4"),
                                fourcc, 25, (box_size, box_size),
                            )
                    else:
                        segment_counters[track_id] = 1
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        current_writers[track_id] = cv2.VideoWriter(
                            os.path.join(tracks_videos_save_path, f"{track_id:04d}_{segment_counters[track_id]:03d}.mp4"),
                            fourcc, 25, (box_size, box_size),
                        )

                    last_frame_numbers[track_id] = frame_number

                    x1, y1, x2, y2 = int(row["x1"] * width), int(row["y1"] * height), int(row["x2"] * width), int(row["y2"] * height)
                    crop, x1, y1, x2, y2 = get_crop(frame, x1, y1, x2, y2, height, width, percent_offset)
                    crop = cv2.resize(crop, (box_size, box_size))
                    current_writers[track_id].write(crop)

            for writer in current_writers.values():
                writer.release()
        end_time = time.time()
        duration = end_time - start_time
        durations.append(duration)
        avg_time = sum(durations) / len(durations)
        videos_left = num_videos - (idx + 1)
        eta = avg_time * videos_left
        print(f"Finished processing {stem} in {duration:.2f} seconds. Estimated time remaining: {eta/60:.2f} minutes ({videos_left} videos left, avg {avg_time:.2f} s/video)")
