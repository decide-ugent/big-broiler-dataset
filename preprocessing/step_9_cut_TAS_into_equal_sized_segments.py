"""Step 9 — cut full track clips into equal-length TAS segments with frame labels.

For each segment, writes a per-frame ground-truth label file (mapped via
``mapping_dict``), the matching label CSV, and the cut MP4. Postural frames
(Standing/Sitting/Lying) are dropped from the action ground truth. Clips with
more than 10% unlabeled frames are skipped.
"""

import argparse
import math
import os
import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from _debug import add_debug_args, restrict, selected_stem

import config
import filename_utils


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cut TAS clips into equal-sized labelled segments.")
    parser.add_argument("--tas-dataset", type=str, default=config.TAS_DATASET_DIR)
    parser.add_argument("--output", type=str, default=None, help="Output CUT dataset root (default: <TAS_DATASET>_CUT).")
    parser.add_argument("--min-segment-frames", type=int, default=int(25 * 10))
    parser.add_argument("--max-segment-frames", type=int, default=int(25 * 60))
    add_debug_args(parser)
    args = parser.parse_args()

    mapping_dict = {
        "Body_Shaking": "Other", "Sneezing": "Other", "Disturbance": "Other",
        "Out_Of_Sight": "Out_Of_Sight", "Swallowing": "Other", "Other": "Other",
        "Scratching": "Scratching", "Neg_Interact": "Other", "Fluffy_Feathers": "Other",
        "Flapping": "Other", "Short_Leg_Move": "Short_Leg_Move", "Explor_Forag": "Explor_Forag",
        "Feather_Pecking": "Feather_Pecking", "Defecating": "Other", "Head_Shaking": "Other",
        "Eat": "Eat", "Locomotion": "Locomotion", "Resting": "Inactive", "Panting": "Panting",
        "Video_Problem": "Other", "Dust_Bathing": "Dust_Bathing", "Preening": "Preening",
        "Drink": "Drink", "Stretching": "Stretching", "Inactive": "Inactive", "Yawn": "Other",
        "Sleeping": "Sleeping",
    }

    minimum_segment_length = args.min_segment_frames
    maximum_segment_length = args.max_segment_frames

    root = args.tas_dataset
    root_output = args.output or (root + "_CUT")
    if os.path.exists(root_output):
        shutil.rmtree(root_output)

    video_folders = restrict(sorted(os.listdir(os.path.join(root, "videos"))), selected_stem(args))
    for folder in tqdm(video_folders):
        info = filename_utils.parse_stem(folder)
        setup_id = info["setup_id"]
        age = info["age"]

        if setup_id == 1 and age <= 22:
            print(f"Skipping {folder} because setup {setup_id} and age {age} is not in the desired range")
            continue

        for video in os.listdir(os.path.join(root, "videos", folder)):
            video_path = os.path.join(root, "videos", folder, video)
            labels_path = os.path.join(root, "labels", folder, video.replace(".mp4", ".csv"))

            df = pd.read_csv(labels_path)
            num_frames = df["frame"].max()
            if num_frames < minimum_segment_length:
                print("segment is too small", num_frames, num_frames / 25, "seconds", labels_path)
                continue

            if num_frames > maximum_segment_length:
                num_clips = math.ceil(num_frames / maximum_segment_length)
                clips = np.array_split(np.arange(num_frames), num_clips)
            else:
                clips = [np.arange(num_frames)]

            base_name = folder + "_" + video.replace(".mp4", "")

            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            for clip_idx, clip_indices in enumerate(clips):
                start_frame = clip_indices[0]
                end_frame = clip_indices[-1] + 1  # end is exclusive

                segment_labels = df[df["frame"].between(start_frame, end_frame - 1, inclusive="both")]

                label_filename = f"{base_name}_{clip_idx:03d}.txt"
                original_label_filename = f"{base_name}_{clip_idx:03d}.csv"
                os.makedirs(os.path.join(root_output, "labels"), exist_ok=True)
                os.makedirs(os.path.join(root_output, "groundTruth"), exist_ok=True)
                os.makedirs(os.path.join(root_output, "videos"), exist_ok=True)

                # Drop postural frames from the action ground truth.
                segment_labels = segment_labels[segment_labels["activity"] != "Standing"]
                segment_labels = segment_labels[segment_labels["activity"] != "Sitting"]
                segment_labels = segment_labels[segment_labels["activity"] != "Lying"]

                num_lines_written = 0
                num_lines_written_other = 0
                with open(os.path.join(root_output, "groundTruth", label_filename), "w") as f:
                    for frame_idx in range(start_frame, end_frame):
                        rows = segment_labels[segment_labels["frame"] == frame_idx]
                        if len(rows) > 0:
                            all_activities = sorted(rows["activity"].unique())
                            if all_activities[0] in mapping_dict:
                                f.write(f"{mapping_dict[all_activities[0]]}\n")
                            else:
                                f.write("Other\n")
                            num_lines_written += 1
                        else:
                            f.write("Other\n")
                            num_lines_written_other += 1

                if num_lines_written_other > 0.1 * (num_lines_written + num_lines_written_other):
                    print("skipping clip", label_filename, num_lines_written_other, num_lines_written)
                    os.remove(os.path.join(root_output, "groundTruth", label_filename))
                    continue

                segment_labels.to_csv(os.path.join(root_output, "labels", original_label_filename), index=False)

                new_video_path = os.path.join(root_output, "videos", f"{base_name}_{clip_idx:03d}.mp4")

                startsecond = start_frame / fps
                endsecond = end_frame / fps

                subprocess.run([
                    "ffmpeg", "-i", video_path,
                    "-ss", str(startsecond),
                    "-to", str(endsecond),
                    "-loglevel", "error",
                    "-c", "copy",
                    new_video_path,
                ])

                expected_frames = end_frame - start_frame
                written_frames = num_lines_written + num_lines_written_other
                if written_frames != expected_frames:
                    print(
                        f"WARNING: label/frame mismatch for {label_filename}: "
                        f"wrote {written_frames} rows "
                        f"({num_lines_written} primary + {num_lines_written_other} other) "
                        f"for expected span of {expected_frames} frames "
                        f"(start={start_frame}, end={end_frame}). Stopping this clip."
                    )
                    break
