"""Step 5 — split per-activity TAD clips into roughly equal-length sub-clips.

Clips shorter than ``min_clip_duration`` are copied as a single segment; longer
clips are segmented with ffmpeg.
"""

import argparse
import os
import subprocess

import cv2
from tqdm import tqdm

from _debug import add_debug_args, matches_stem, selected_stem

import config


def split_clips(root_to_VIB_unsplit, root_output_path, min_clip_duration, execute_split, stem=None):
    os.makedirs(root_output_path, exist_ok=True)
    actions_bar = tqdm(os.listdir(os.path.join(root_to_VIB_unsplit)))

    for action in actions_bar:
        for vid in os.listdir(os.path.join(root_to_VIB_unsplit, action)):
            if stem and not matches_stem(vid, stem):
                continue
            vid_path = os.path.join(root_to_VIB_unsplit, action, vid)

            vid_id = vid.split(".")[0]
            out_path = os.path.join(root_output_path, action, vid_id)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            cap = cv2.VideoCapture(vid_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            duration_seconds = num_frames / fps if fps else 0

            if duration_seconds <= min_clip_duration:
                command = f"cp {vid_path} {out_path + '_999.mp4'}"
                if execute_split:
                    subprocess.call(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                num_clips = int(duration_seconds / min_clip_duration)
                optimal_clip_duration = duration_seconds / num_clips

                actions_bar.set_postfix({
                    "Action": f"{action[:12]:<12}",
                    "Duration": f"{duration_seconds:07.3f}s",
                    "Clips": f"{num_clips:03d}",
                    "ClipDur": f"{optimal_clip_duration:07.3f}s",
                })
                command = f"ffmpeg -i {vid_path} -c copy -map 0 -segment_time {optimal_clip_duration:.3f} -f segment -reset_timestamps 1 {out_path}_%03d.mp4"
                if execute_split:
                    subprocess.call(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# (TAD context dir suffix, min clip duration in seconds)
TAD_CONTEXTS = [
    ("32F", 1.6),   # 40 frames at 25 fps
    ("64F", 3.0),   # 75 frames at 25 fps
    ("128F", 6.0),  # 150 frames at 25 fps
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split TAD clips into equal-sized segments.")
    parser.add_argument("--processed-root", type=str, default=config.PROCESSED_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="List actions only; do not run ffmpeg/cp.")
    add_debug_args(parser)
    args = parser.parse_args()

    stem = selected_stem(args)
    execute_split = not args.dry_run

    for suffix, min_clip_duration in TAD_CONTEXTS:
        root_to_TAD_dataset = os.path.join(args.processed_root, f"TAD_DATASET_320_20P_{suffix}")
        seconds_tag = str(min_clip_duration).replace(".", "_")
        root_output_path = os.path.join(args.processed_root, f"TAD_DATASET_320_20P_{suffix}_{seconds_tag}S")
        if not os.path.isdir(root_to_TAD_dataset):
            print(f"Skipping {root_to_TAD_dataset} (does not exist)")
            continue
        print(f"Splitting {root_to_TAD_dataset} into {root_output_path} with min_clip_duration {min_clip_duration}")
        split_clips(root_to_TAD_dataset, root_output_path, min_clip_duration, execute_split, stem=stem)
